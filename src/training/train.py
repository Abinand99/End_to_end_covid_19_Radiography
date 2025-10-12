from tqdm import tqdm
import torch
import torch.nn as nn
# import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

def train_model( model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs =25,patience = 5, device = None):
  train_losses = []
  val_losses = []
  val_accuracies = []
  early_stopping = 0

  best_val_acc = 0.0
  best_model_wts = None

  # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  model = model.to(device)

  # progress_bar = tqdm(range(num_epochs), desc="Training", dynamic_ncols=True)
  
  for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0

    batch_loader = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} Training", unit="batch", leave=True, dynamic_ncols=True)
    for inputs, labels in batch_loader:
      inputs, labels = inputs.to(device), labels.to(device)
      # print(optimizer)
      
      optimizer.zero_grad()

      outputs = model(inputs)
      # print("outputs",outputs)
      # print(torch.max(outputs.data,1))
      loss = criterion(outputs,labels)
      # print("Before back =",loss)
      loss.backward()
      optimizer.step()
      # print(loss.item())
      # print("===>After back =",loss.item()*input.size(0))
      running_loss += loss.item()*inputs.size(0)

    epoch_train_loss = running_loss/len(train_loader.dataset)
    train_losses.append(epoch_train_loss)
    # print(model.eval())
    # break
    
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
      val = tqdm(val_loader, desc=f"Epoch {epoch+1} validation", unit="val_batch", leave=True, dynamic_ncols=False)
      for inputs,labels in val:
        inputs , labels = inputs.to(device), labels.to(device)

        outputs = model(inputs)

        loss = criterion(outputs,labels)
        val_loss += loss.item()*inputs.size(0)

        _,predicted = torch.max(outputs.data,1) # gives the max index value,index_position 
        # print(labels.size(0))

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_val_loss = val_loss/len(val_loader.dataset)
    epoch_val_acc = correct/total 

    val_losses.append(epoch_val_loss)
    val_accuracies.append(epoch_val_acc)

    scheduler.step(epoch_val_loss)

    if epoch_val_acc > best_val_acc:
      best_val_acc = epoch_val_acc
      best_model_wts = model.state_dict().copy()
      torch.save(best_model_wts,'best_model.pth')
      print("New model saved")
      early_stopping = 1
    else:
      early_stopping += 1
 
    
    # print(f'Epoch {epoch+1}/{num_epochs}:')
    print(f'Epoch {epoch+1}/{num_epochs} => Train Loss: {epoch_train_loss:.4f}, Val Loss: {epoch_val_loss:.4f}, Val Acc: {epoch_val_acc:.4f}')
    # tqdm.write(f"Epoch {epoch+1}/{num_epochs} | "
    #             f"Train Loss: {epoch_train_loss:.4f} | "
    #             f"Val Loss: {epoch_val_loss:.4f} | "
    #             f"Val Acc: {epoch_val_acc:.4f}")


    # if early_stopping >= patience:
    #     print(f"Early stopping {epoch+1} after {patience} no improvement.")
    #     break

  model.load_state_dict(best_model_wts)
  return model, train_losses, val_losses, val_accuracies

def setup_training(model, class_weights, device,learning_rate,weight_decay):
  criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
  optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
  scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
  return scheduler,criterion,optimizer