import os
import nibabel as nib
import numpy as np
import torch
from tqdm import tqdm
from torch.utils.data import Dataset
from sklearn.model_selection import StratifiedShuffleSplit




# Assumiamo che la classe ADNIDatasetSagittalSlices sia definita come nella risposta precedente
class ADNIDatasetSagittalSlices(Dataset):
    """
    Dataset che tratta OGNUNA delle 20 slice SAGITTALI centrali 
    di ogni paziente come un campione separato.
    """
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.slices_info = [] 
        self._label_map = {'AD': 1, 'CN': 0}
        self._prepare_data()

    def _prepare_data(self):

        for folder in os.listdir(self.root_dir):
            if folder in self._label_map:
                subfolder_path2 = os.path.join(self.root_dir, folder)
                for image_filename in os.listdir(subfolder_path2):
                    path = os.path.join(subfolder_path2, image_filename)
                    if os.path.isdir(path):
                        nii_files = [f for f in os.listdir(path) if f.endswith('.nii') or f.endswith('.nii.gz')]
                        if nii_files:
                            image_path = os.path.join(path, nii_files[0])
                            label = self._label_map[folder]
                            for slice_offset in range(20):
                                self.slices_info.append({
                                    'image_path': image_path,
                                    'label': label,
                                    'slice_offset': slice_offset
                                })
    
    def __len__(self):
        return len(self.slices_info)
    
    def get_labels(self):
        return [d['label'] for d in self.slices_info]

    def __getitem__(self, idx):
        sample_info = self.slices_info[idx]
        image_path = sample_info['image_path']
        label = sample_info['label']
        slice_offset = sample_info['slice_offset']
        image_data = nib.load(image_path).get_fdata()
        mid_point = image_data.shape[0] // 2
        start_index = mid_point - 10
        slice_index = start_index + slice_offset
        single_slice = image_data[slice_index, :, :]
        image_tensor = torch.tensor(single_slice).float().unsqueeze(0)
        
        if self.transform:
            image_tensor = self.transform(image_tensor)
            
        return {'image': image_tensor, 'label': torch.tensor(label, dtype=torch.long)}
    
    
import tqdm
def train(model, loader, criterion, optimizer, device):
    model.train()  
    running_loss = 0.0
    correct_train = 0
    total_train = 0

    for batch in tqdm.tqdm(loader, desc="Training"):
        images = batch['image'].to(device)
        labels = batch['label'].to(device)
        
        labels = labels.unsqueeze(1).float()

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        
        preds = torch.round(torch.sigmoid(outputs))
        total_train += labels.size(0)
        correct_train += (preds == labels).sum().item()

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = correct_train / total_train
    print(f"Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.4f}")
    return epoch_loss, epoch_acc

def validate(model, loader, criterion, device):
    model.eval()  # Imposta il modello in modalità valutazione
    val_loss = 0.0
    correct_val = 0
    total_val = 0
    
    with torch.no_grad():  # Disabilita il calcolo dei gradienti
        for batch in tqdm.tqdm(loader, desc="Validating"):
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            labels = labels.unsqueeze(1).float()

            outputs = model(images)
            loss = criterion(outputs, labels)
            
            val_loss += loss.item() * images.size(0)
            
            preds = torch.round(torch.sigmoid(outputs))
            total_val += labels.size(0)
            correct_val += (preds == labels).sum().item()

    val_epoch_loss = val_loss / len(loader.dataset)
    val_epoch_acc = correct_val / total_val
    print(f"Validation Loss: {val_epoch_loss:.4f} | Validation Acc: {val_epoch_acc:.4f}")
    return (val_epoch_loss, val_epoch_acc)
    