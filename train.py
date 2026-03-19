import torch
from torch import optim, nn
from torch.utils.data import DataLoader, random_split
import torch.nn.functional as F
from tqdm import tqdm

from Model.unet import UNet 
from Model.dataset import Loader

import sys
import logging
logger = logging.getLogger(__name__)


def setup_logging():
    logging.basicConfig(filename='train_outputs.log', 
                        level=logging.INFO, 
                        format='[%(asctime)s] -> %(levelname)-8s: %(message)s')
    
    # log to file AND on console
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    formatter = logging.Formatter(fmt='%(levelname)s: %(message)s')
    console.setFormatter(formatter)
    logging.getLogger(__name__).addHandler(console)



setup_logging()




def dice_loss(logits, targets, eps=1e-6):
    probs = torch.sigmoid(logits)
    probs = probs.view(-1)
    targets = targets.view(-1)

    intersection = (probs * targets).sum()
    dice = (2*intersection + eps) / (probs.sum() + targets.sum() + eps)
    return 1 - dice

def combined_loss(logits, targets):
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    d   = dice_loss(logits, targets)
    return 0.5*bce + 0.5*d




def train_model(train_dataloader, val_dataloader, model, optimizer, criterion, num_epochs, save_path, device="cpu"):
    # training
    for epoch in tqdm(range(num_epochs)):

        # training loop
        model.train()
        train_running_loss = 0
        for idx, img_mask in enumerate(tqdm(train_dataloader)):
            img = img_mask[0].float().to(device)
            mask = img_mask[1].float().to(device)

            # make a prediction
            y_pred = model(img)

            # reset gradients
            optimizer.zero_grad()

            # calculate loss
            #loss = criterion(y_pred, mask)
            loss = combined_loss(y_pred, mask)
            #loss = combined_loss(y_pred, mask)
            train_running_loss += loss.item()

            # update weights            
            loss.backward()
            optimizer.step()


        train_loss = train_running_loss / (idx + 1)


        # evaluation loop
        model.eval()
        val_running_loss = 0
        with torch.no_grad():
            for idx, img_mask in enumerate(tqdm(val_dataloader)):
                img = img_mask[0].float().to(device)
                mask = img_mask[1].float().to(device)

                y_pred = model(img)
                #loss = criterion(y_pred, mask)
                loss = combined_loss(y_pred, mask)

                val_running_loss += loss.item()
            
            val_loss = val_running_loss / (idx + 1)


        logger.info("-"*30)
        logger.info(f"Train Loss EPOCH {epoch+1}: {train_loss:.4f}")
        logger.info(f"Valid Loss EPOCH {epoch+1}. {val_loss:.4f}")
        logger.info("-"*30)

        
    torch.save(model.state_dict(), save_path)
    #logger.info(f"Training complete: {save_path}")




def create_and_train_model(data_path, batch_size, num_epochs, num_images, save_path, learning_rate, device="cpu"):
    train_dataset = Loader(data_path, num_images)

    generator = torch.Generator().manual_seed(torch.seed())
    #train_dataset, val_dataset, _ = random_split(train_dataset, [0.4, 0.1, 0.5], generator=generator) # 80% train data, 20% test data
    train_dataset, val_dataset = random_split(train_dataset, [0.8, 0.2], generator=generator) # 80% train data, 20% test data

    train_dataloader = DataLoader(dataset=train_dataset,
                                batch_size=batch_size,
                                shuffle=True)
    val_dataloader = DataLoader(dataset=val_dataset,
                                batch_size=batch_size,
                                shuffle=True)
    
    model = UNet(in_channels=3, num_classes=1).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)   # type of optimizer for modifying weights
    criterion = nn.BCEWithLogitsLoss()                              # loss function

    train_model(train_dataloader=train_dataloader, 
                val_dataloader=val_dataloader, 
                model=model, 
                optimizer=optimizer, 
                criterion=criterion, 
                num_epochs=num_epochs, 
                save_path=save_path,
                device=device)


def improve_model(model_path, data_path, batch_size, num_epochs, num_images, save_path, learning_rate, device="cpu"):
    train_dataset = Loader(data_path, num_images)

    generator = torch.Generator().manual_seed(torch.seed())
    #train_dataset, val_dataset, _ = random_split(train_dataset, [0.4, 0.1, 0.5], generator=generator) # 80% train data, 20% test data
    train_dataset, val_dataset = random_split(train_dataset, [0.8, 0.2], generator=generator) # 80% train data, 20% test data

    train_dataloader = DataLoader(dataset=train_dataset,
                                batch_size=batch_size,
                                shuffle=True)
    val_dataloader = DataLoader(dataset=val_dataset,
                                batch_size=batch_size,
                                shuffle = True)
    
    model = UNet(in_channels=3, num_classes=1).to(device)
    model.load_state_dict(torch.load(model_path, map_location=torch.device(device)))

    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)   # type of optimizer for modifying weights
    criterion = nn.BCEWithLogitsLoss()                              # loss function

    train_model(train_dataloader=train_dataloader, 
                val_dataloader=val_dataloader, 
                model=model, 
                optimizer=optimizer, 
                criterion=criterion, 
                num_epochs=num_epochs, 
                save_path=save_path,
                device=device)





if __name__ == "__main__":
    LEARNING_RATE = 2e-4
    BATCH_SIZE = 4  # smaller batch size; used to be way too high
    NUM_IMAGES = None # None for entire dataset
    EPOCHS = 5      # or 10
    DATA_PATH = "Data/"
    MODEL_PATH = "Model/models/model12.pth"
    MODEL_SAVE_PATH = "Model/models/model69.pth"

    model_save_path = MODEL_SAVE_PATH
    model_path = None

    logger.info("")

    if len(sys.argv) == 2:
        model_save_path = sys.argv[1]
    elif len(sys.argv) == 3:
        model_path = sys.argv[1]
        model_save_path = sys.argv[2]
        logger.info(f"Improving model: {model_path}")


    # select the device to be used
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    logger.info(f"CUDA is{" not" if device == "cpu" else ""} available.")
    logger.info(f"Using device: {torch.cuda.get_device_name(0) if device != "cpu" else "cpu"}")


    logger.info(f"Trained model will be saved as: {model_save_path}")

    if model_path is None:
        create_and_train_model(DATA_PATH, BATCH_SIZE, EPOCHS, NUM_IMAGES, model_save_path, LEARNING_RATE, device)
    else: improve_model(model_path, DATA_PATH, BATCH_SIZE, EPOCHS, NUM_IMAGES, model_save_path, LEARNING_RATE, device)

