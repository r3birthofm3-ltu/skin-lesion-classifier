import torch
import torch.nn as nn
import torchvision

device = torch.device("cpu")
if torch.cuda.is_available():
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

# TODO Task 1c - Implement a SimpleBNConv

class SimpleBNConv(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.seq = nn.Sequential(
        nn.Conv2d(3, 8, 3),
        nn.ReLU(),
        nn.BatchNorm2d(8),
        nn.MaxPool2d(2),

        nn.Conv2d(8, 16, 3),
        nn.ReLU(),
        nn.BatchNorm2d(16),
        nn.MaxPool2d(2),
        
        nn.Conv2d(16, 32, 3),
        nn.ReLU(),
        nn.BatchNorm2d(32),
        nn.MaxPool2d(2),
        
        nn.Conv2d(32, 64, 3),
        nn.ReLU(),
        nn.BatchNorm2d(64),
        nn.MaxPool2d(2),
        
        nn.Conv2d(64, 128, 3),
        nn.ReLU(),
        nn.BatchNorm2d(128),
        nn.MaxPool2d(2)        
    )
        self.feature_size = 128 * 5 * 7
        print(f"Feature size: {self.feature_size}")

        self.mlp = MLP(device, input_size = self.feature_size, output_size = 7)

        self.seq = self.seq.to(device)

    def forward(self, x):
        x = self.seq(x)
        x = self.mlp(x)
        return x    
      
    
class MLP(nn.Module):
    def __init__(self, device, input_size, output_size):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, output_size)            
        )
        self.to(device)

    def forward(self, x):
        return self.mlp(x)  
    


# TODO Task 1f - Create a model from a pre-trained model from the torchvision
#  model zoo.

from torchvision.models import resnet18, ResNet18_Weights

def ConsForResNet18():
        modelrn = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        #print(model)
        for param in modelrn.parameters():
             param.requires_grad = False
        features = modelrn.fc.in_features
        print(f"Feature size: {features}")
        modelrn.fc = nn.Linear(features, 7)
        modelrn = modelrn.to(device)
        return modelrn

def ConsForResNet18_tuned():
        rn_tuned = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        features = rn_tuned.fc.in_features
        print(f"Feature size: {features}")
        rn_tuned.fc = nn.Linear(features, 7)
        rn_tuned = rn_tuned.to(device)
        return rn_tuned


# TODO Task 1g - Create your own models
class ImageScans(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.conv_layers = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), #input: 224, 298
        nn.ReLU(),
        nn.BatchNorm2d(32),
        nn.MaxPool2d(2),

        nn.Conv2d(32, 64, 3, padding=1), #input: 112, 149
        nn.ReLU(),
        nn.BatchNorm2d(64),
        nn.MaxPool2d(2),
        
        nn.Conv2d(64, 128, 3, padding=1), #input: 56, 74
        nn.ReLU(),
        nn.BatchNorm2d(128),
        nn.MaxPool2d(2),
        
        nn.Conv2d(128, 256, 3, padding=1), #input: 28, 37
        nn.ReLU(),
        nn.BatchNorm2d(256),
        nn.MaxPool2d(2),
      
    )
        self.feed = 256 * 14 * 18 #64512
        print(f'FC Input: {self.feed}')

        self.fc_layers = nn.Sequential(

        nn.Flatten(),
        nn.Dropout(0.5),
        nn.Linear(self.feed, 512),
        nn.ReLU(),
        nn.Linear(512, 128),
        nn.ReLU(),
        nn.Dropout(0.25),
        nn.Linear(128, 7),       
    )
        

    def forward(self, x):
        x = self.conv_layers(x)        
        x = self.fc_layers(x)
        return x 

