import os
from PIL import Image
from torch.utils.data.dataset import Dataset
from torchvision import transforms



class Loader(Dataset):
    def __init__(self, root_path, size = None, test=False):
        self.root_path = root_path

        if test:
            self.images = sorted([root_path+"/manual_test/"+i for i in os.listdir(root_path+"/manual_test/")])
            self.masks = sorted([root_path+"/manual_test_masks/"+i for i in os.listdir(root_path+"/manual_test_masks/")])
        else:
            self.images = sorted([root_path+"/train/"+i for i in os.listdir(root_path+"/train/")])
            self.masks = sorted([root_path+"/train_masks/"+i for i in os.listdir(root_path+"/train_masks/")])

        # set batch size
        epoch_size = min(len(self.images), size if size is not None else 100)

        self.images = self.images[:epoch_size]
        self.masks = self.masks[:epoch_size]

        self.transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor()
        ])

    def __getitem__(self, index):
        img = Image.open(self.images[index]).convert("RGB")
        mask = Image.open(self.masks[index]).convert("L")

        return self.transform(img) / 255.0, self.transform(mask) / 255.0
    
    def __len__(self):
        return len(self.images)
    
    def single_image(path, mask_path):
        transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor()
        ])

        try:
            img = Image.open(path).convert("RGB")
            mask = Image.open(mask_path).convert("L")
            return transform(img) / 255.0, transform(mask) / 255.0
        except:
            print(F"Unable to load image: {path}.")
            return None
        
