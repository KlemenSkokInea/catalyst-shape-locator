import torch
from torch import optim, nn
from torch.utils.data import DataLoader, random_split
import torch.nn.functional as F
from torchvision import transforms # type: ignore

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from Model.unet import UNet
from Model.dataset import Loader





def show_image(original, prediction):

    original = original.squeeze(0).cpu().detach()
    original = original.permute(1, 2, 0)

    prediction = prediction.squeeze(0).cpu().detach()
    prediction = prediction.permute(1, 2, 0)
    prediction[prediction > 0] = 1
    prediction[prediction < 0] = 0

    fig = plt.figure()
    for i in range(1, 3): 
        fig.add_subplot(1, 2, i)
        if i == 1:
            plt.imshow(original, cmap="gray")
        else:
            plt.imshow(prediction, cmap="gray")
    plt.show()

    # original image
    plt.imshow(original, cmap='gray')
    plt.title('Input image')
    plt.axis('off')
    plt.show()

    # predicted mask
    plt.imshow(prediction, cmap='gray')
    plt.title('Predicted mask')
    plt.axis('off')
    plt.show()



def single_image_inference_original(image_pth, model_pth, device):
    model = UNet(in_channels=3, num_classes=1).to(device)
    model.load_state_dict(torch.load(model_pth, map_location=torch.device(device)))

    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor()])

    img = transform(Image.open(image_pth)).float().to(device)
    img = img.unsqueeze(0)
   
    pred_mask = model(img)

    img = img.squeeze(0).cpu().detach()
    img = img.permute(1, 2, 0)

    pred_mask = pred_mask.squeeze(0).cpu().detach()
    pred_mask = pred_mask.permute(1, 2, 0)
    pred_mask[pred_mask < 0]=0
    pred_mask[pred_mask > 0]=1

    fig = plt.figure()
    for i in range(1, 3): 
        fig.add_subplot(1, 2, i)
        if i == 1:
            plt.imshow(img, cmap="gray")
        else:
            plt.imshow(pred_mask, cmap="gray")
    plt.show()




def single_image_inference_v1(image_pth, model_pth, device):
    model = UNet(in_channels=3, num_classes=1).to(device)
    model.load_state_dict(torch.load(model_pth, map_location=torch.device(device)))

    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor()])

    img = transform(Image.open(image_pth)).float().to(device)
    img = img.unsqueeze(0)
   
    with torch.no_grad():
        logits = model(img)
        probs = torch.sigmoid(logits)
        pred_mask = (probs > 0.5).float()

    img = img.squeeze(0).cpu().detach()
    img = img.permute(1, 2, 0)

    pred_mask = pred_mask.squeeze().cpu().numpy()

#    pred_mask = pred_mask.squeeze(0).cpu().detach()
#    pred_mask = pred_mask.permute(1, 2, 0)
    #pred_mask = pred_mask * 255.0

    #pred_mask[pred_mask < 0]=0
    #pred_mask[pred_mask > 0]=1

    fig = plt.figure()
    for i in range(1, 3): 
        fig.add_subplot(1, 2, i)
        if i == 1:
            plt.imshow(img.cpu().numpy())
        else:
            plt.imshow(pred_mask, cmap="gray")
    plt.show()


def single_image_inference_v2(image_pth, model_pth, device):
    model = UNet(in_channels=3, num_classes=1).to(device)
    model.load_state_dict(torch.load(model_pth, map_location=torch.device(device)))

    transform = transforms.Compose([
        transforms.Resize((512, 512), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor()])

    img = transform(Image.open(image_pth)).float().to(device)
    img = img.unsqueeze(0)


    with torch.no_grad():
        logits = model(img)
        probs = torch.sigmoid(logits)
        #pred_mask = (probs > 0.1).float()
        pred_mask = probs.float()

    print(f"logits size: {logits.size()}")
    print(f"probs size: {probs.size()}")
    print(f"pred_mask size: {pred_mask.size()}")
    print("="*30)
    print("logits:", logits.min().item(), logits.max().item())
    print("probs :", probs.min().item(), probs.max().item())
    print("mask  :", pred_mask.min().item(), pred_mask.max().item())

    unique_vals = torch.unique(img)
    print("unique image values:", unique_vals)
    unique_vals = torch.unique(pred_mask)
    print("unique mask values:", unique_vals)



    img_np = img.squeeze().permute(1,2,0).cpu().numpy()
    mask_np = pred_mask.squeeze().cpu().numpy()

    plt.figure(figsize=(10,5))


    plt.subplot(1,2,1)
    plt.imshow(img_np)
    plt.title(image_pth.split('/')[-1])
    plt.axis('off')

    plt.subplot(1,2,2)
    plt.imshow(mask_np, cmap='gray')
    plt.title(model_pth.split('/')[-1])
    plt.axis('off')

    plt.show()





if __name__ == "__main__":
    model_path = "Model/models/model14.pth"
    image_path = "Data/train/8354442.png"
    mask_path = "Data/manual_test_masks/8423746.png"

    device = "cuda" if torch.cuda.is_available() else "cpu"

    single_image_inference_v2(image_path, model_path, device)

