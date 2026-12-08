import torch
import sys
import time

gpus = sys.argv[1]

def activation(x):
    return 1/(1+torch.exp(-x))


torch.manual_seed(7) 
 
features = torch.randn((40000, 40000))
#print(features)
weights = torch.randn_like(features)
#bias = torch.randn((1, 1))

device = torch.device("cuda:{}".format(gpus))

features00 = features.to(device)
weights00 = weights.to(device)



while(1):
    y = activation(torch.sum(features00 * weights00))
    y = activation((features00 * weights00).sum())
    y = activation(torch.sum(features00 * weights00))
    y = activation((features00 * weights00).sum())
    y = activation(torch.sum(features00 * weights00))
    y = activation((features00 * weights00).sum())
    y = activation(torch.sum(features00 * weights00))
    y = activation((features00 * weights00).sum())
    y = activation(torch.sum(features00 * weights00))
    y = activation((features00 * weights00).sum())
    y = activation(torch.sum(features00 * weights00))
    y = activation((features00 * weights00).sum())
    y = activation(torch.sum(features00 * weights00))
    y = activation((features00 * weights00).sum())
    y = activation(torch.sum(features00 * weights00))
    y = activation((features00 * weights00).sum())
    y = activation(torch.sum(features00 * weights00))
    y = activation((features00 * weights00).sum())
    y = activation(torch.sum(features00 * weights00))
    y = activation((features00 * weights00).sum())
    #time.sleep(0.05)


