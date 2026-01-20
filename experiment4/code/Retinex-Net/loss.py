import torch
import torch.nn as nn
import torch.nn.functional as F

class RetinexLoss(nn.Module):
    def __init__(self, device):
        super(RetinexLoss, self).__init__()
        self.device = device

    def gradient(self, input_tensor, direction):
        self.smooth_kernel_x = torch.FloatTensor([[0, 0], [-1, 1]]).view((1, 1, 2, 2)).to(self.device)
        self.smooth_kernel_y = torch.transpose(self.smooth_kernel_x, 2, 3)

        if direction == "x":
            kernel = self.smooth_kernel_x
        elif direction == "y":
            kernel = self.smooth_kernel_y

        B, C, H, W = input_tensor.size()

        grad_out = torch.abs(F.conv2d(input_tensor, kernel.repeat(C, 1, 1, 1), stride=1, padding=1, groups=C))

        return grad_out[:, :, 0:H, 0:W]

    def ave_gradient(self, input_tensor, direction):
        return F.avg_pool2d(self.gradient(input_tensor, direction), kernel_size=3, stride=1, padding=1)

    def smooth(self, input_I, input_R):

        input_R_gray = 0.299*input_R[:,0,:,:] + 0.587*input_R[:,1,:,:] + 0.114*input_R[:,2,:,:]
        input_R_gray = input_R_gray.unsqueeze(1)
        
        return torch.mean(
            self.gradient(input_I, "x") * torch.exp(-10 * self.ave_gradient(input_R_gray, "x")) +
            self.gradient(input_I, "y") * torch.exp(-10 * self.ave_gradient(input_R_gray, "y"))
        )

    def decom_loss(self, input_low, input_high, R_low, I_low, R_high, I_high):

        I_low_3 = torch.cat([I_low, I_low, I_low], dim=1)
        I_high_3 = torch.cat([I_high, I_high, I_high], dim=1)
        
        recon_loss_low = torch.mean(torch.abs(R_low * I_low_3 - input_low))
        recon_loss_high = torch.mean(torch.abs(R_high * I_high_3 - input_high))
        
        recon_loss_mutal_low = torch.mean(torch.abs(R_high * I_low_3 - input_low))
        recon_loss_mutal_high = torch.mean(torch.abs(R_low * I_high_3 - input_high))
        
        equal_R_loss = torch.mean(torch.abs(R_low - R_high))
        
        Ismooth_loss_low = self.smooth(I_low, R_low)
        Ismooth_loss_high = self.smooth(I_high, R_high)
        
        loss_Decom = recon_loss_low + recon_loss_high + \
                     0.001 * recon_loss_mutal_low + 0.001 * recon_loss_mutal_high + \
                     0.1 * Ismooth_loss_low + 0.1 * Ismooth_loss_high + \
                     0.01 * equal_R_loss
        return loss_Decom

    def relight_loss(self, input_high, R_low, I_delta):

        I_delta_3 = torch.cat([I_delta, I_delta, I_delta], dim=1)
        
        relight_loss = torch.mean(torch.abs(R_low * I_delta_3 - input_high))
        Ismooth_loss_delta = self.smooth(I_delta, R_low)
        
        loss_Relight = relight_loss + 3 * Ismooth_loss_delta
        return loss_Relight