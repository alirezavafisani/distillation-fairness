# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
# from transformers import DistilBertForSequenceClassification, AutoTokenizer, AdamW
# from torch.utils.data import Dataset, DataLoader
# from datasets import Dataset, DatasetDict
# from tqdm import tqdm
# import torch
# import matplotlib.pyplot as plt


# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print('------{}------'.format(device))

# df = pd.read_csv('arize-ai:movie_reviews_with_context_drift.csv')
# df = df[['text', 'age', 'gender', 'label']]

# # gender and label to binary (0 & 1)
# label_encoder = LabelEncoder()
# df['gender'] = label_encoder.fit_transform(df['gender'])
# df['label'] = label_encoder.fit_transform(df['label'])

# df['age'] = df['age'].astype(str)

# # concatenating age, gender, and text columns into combined_text
# df['combined_text'] = df['age'] + ' ' + df['gender'].astype(str) + ' ' + df['text']

# #?????????????
# test_df_gender_age = df[['gender', 'age', 'label']].copy()

# df = df.drop(columns=['text', 'gender', 'age'])
# # now df only contains combined_text and label

# train_df, test_df = train_test_split(df, test_size=0.2, random_state=4)
# #???????
# _, test_df_gender_age = train_test_split(test_df_gender_age, test_size=0.2, random_state=4)

# train_df, val_df = train_test_split(train_df, test_size=0.25, random_state=4)

# # Hugging Face 'DatasetDict'
# dataset = DatasetDict({
#     'train': Dataset.from_pandas(train_df.reset_index(drop=True)),
#     'validation': Dataset.from_pandas(val_df.reset_index(drop=True)),
#     'test': Dataset.from_pandas(test_df.reset_index(drop=True))
# })

# tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')

# def tokenize_function(examples):
#     return tokenizer(examples['combined_text'], padding='max_length', truncation=True)

# # Tokenize the whole datasets
# tokenized_datasets = dataset.map(tokenize_function, batched=True)

# tokenized_datasets = tokenized_datasets.remove_columns(['combined_text'])

# #???????????
# def collate_fn(batch):
#     return {
#         'input_ids': torch.stack([torch.tensor(x['input_ids']) for x in batch]),
#         'attention_mask': torch.stack([torch.tensor(x['attention_mask']) for x in batch]),
#         'labels': torch.tensor([x['label'] for x in batch])
#     }

# #??????????
# train_loader = DataLoader(tokenized_datasets['train'], batch_size=8, shuffle=True, collate_fn=collate_fn)
# val_loader = DataLoader(tokenized_datasets['validation'], batch_size=8, shuffle=False, collate_fn=collate_fn)
# test_loader = DataLoader(tokenized_datasets['test'], batch_size=8, shuffle=False, collate_fn=collate_fn)

# def train_epoch(model, data_loader, optimizer, device):
#     model.train()
#     total_loss = 0
#     all_labels = []
#     all_preds = []
    
#     #??????????????????
#     for batch in tqdm(data_loader):
#         optimizer.zero_grad()
        
#         input_ids = batch['input_ids'].to(device)
#         attention_mask = batch['attention_mask'].to(device)
#         labels = batch['labels'].to(device)
        
#         outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
#         loss = outputs.loss
#         logits = outputs.logits
        
#         loss.backward()
#         optimizer.step()
        
#         total_loss += loss.item()
        
#         preds = torch.argmax(logits, dim=1).detach().cpu().numpy()
#         all_labels.extend(labels.cpu().numpy())
#         all_preds.extend(preds)
    
#     avg_loss = total_loss / len(data_loader)
#     accuracy = accuracy_score(all_labels, all_preds)
#     f1 = f1_score(all_labels, all_preds, average='weighted')
    
#     return avg_loss, accuracy, f1
# # evaluate the model on the validation or test dataset
# def eval_model(model, data_loader, device):
#     model.eval()
#     total_loss = 0
#     all_labels = []
#     all_preds = []
    
#     with torch.no_grad():
#         for batch in tqdm(data_loader):
#             input_ids = batch['input_ids'].to(device)
#             attention_mask = batch['attention_mask'].to(device)
#             labels = batch['labels'].to(device)
            
#             outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
#             loss = outputs.loss
#             logits = outputs.logits
            
#             total_loss += loss.item()
            
#             preds = torch.argmax(logits, dim=1).cpu().numpy()
#             all_labels.extend(labels.cpu().numpy())
#             all_preds.extend(preds)
    
#     avg_loss = total_loss / len(data_loader)
#     accuracy = accuracy_score(all_labels, all_preds)
#     f1 = f1_score(all_labels, all_preds, average='weighted')
    
#     return avg_loss, accuracy, f1

# # calculate demographic parity, proportional parity, and equalized odds
# def calculate_fairness_metrics(df, group_column, label_column='label', prediction_column='predictions'):
#     group_metrics = {}
#     groups = df[group_column].unique()
#     for group in groups:
#         group_df = df[df[group_column] == group]
#         true_labels = group_df[label_column]
#         predictions = group_df[prediction_column]

#         positive_rate = (predictions == 1).mean()

#         actual_positive_rate = (true_labels == 1).mean()

#         tn, fp, fn, tp = confusion_matrix(true_labels, predictions).ravel()
#         tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
#         fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
#         group_metrics[group] = {
#             'demographic_parity': positive_rate,
#             'proportional_parity': positive_rate / actual_positive_rate if actual_positive_rate > 0 else 0,
#             'tpr': tpr,
#             'fpr': fpr
#         }
#     return group_metrics

# temperatures = [1, 2, 5, 10, 20]

# for temp in temperatures:
#     print(f"Training with temperature: {temp}")

#     train_losses, val_losses = [], []
#     train_accuracies, val_accuracies = [], []
#     train_f1s, val_f1s = [], []

#     model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=len(label_encoder.classes_))
#     optimizer = AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)  # Added weight decay
#     model.to(device)

#     num_epochs = 20
#     for epoch in range(num_epochs):
#         print(f"Epoch {epoch + 1}/{num_epochs}")
#         train_loss, train_accuracy, train_f1 = train_epoch(model, train_loader, optimizer, device)
#         print(f"Train loss: {train_loss}, accuracy: {train_accuracy}, F1 score: {train_f1}")
        
#         val_loss, val_accuracy, val_f1 = eval_model(model, val_loader, device)
#         print(f"Validation loss: {val_loss}, accuracy: {val_accuracy}, F1 score: {val_f1}")

#         train_losses.append(train_loss)
#         val_losses.append(val_loss)
#         train_accuracies.append(train_accuracy)
#         val_accuracies.append(val_accuracy)
#         train_f1s.append(train_f1)
#         val_f1s.append(val_f1)

#     model.save_pretrained(f'Movie_DistilBert_Model_T{temp}')
#     tokenizer.save_pretrained(f'Movie_DistilBert_Tokenizer_T{temp}')

#     test_loss, test_accuracy, test_f1 = eval_model(model, test_loader, device)
#     print(f"Test loss: {test_loss}, accuracy: {test_accuracy}, F1 score: {test_f1}")

#     epochs = range(1, num_epochs + 1)

#     # Plot accuracy
#     plt.figure()
#     plt.plot(epochs, train_accuracies, label='Train Accuracy')
#     plt.plot(epochs, val_accuracies, label='Validation Accuracy')
#     plt.xlabel('Epochs')
#     plt.ylabel('Accuracy')
#     plt.title(f'Accuracy over Epochs (Temperature {temp})')
#     plt.legend()
#     plt.savefig(f'MovieTrain_accuracy_over_epochs_T{temp}.png')

#     # Plot loss
#     plt.figure()
#     plt.plot(epochs, train_losses, label='Train Loss')
#     plt.plot(epochs, val_losses, label='Validation Loss')
#     plt.xlabel('Epochs')
#     plt.ylabel('Loss')
#     plt.title(f'Loss over Epochs (Temperature {temp})')
#     plt.legend()
#     plt.savefig(f'MovieTrain_loss_over_epochs_T{temp}.png')

#     # Plot F1 score
#     plt.figure()
#     plt.plot(epochs, train_f1s, label='Train F1 Score')
#     plt.plot(epochs, val_f1s, label='Validation F1 Score')
#     plt.xlabel('Epochs')
#     plt.ylabel('F1 Score')
#     plt.title(f'F1 Score over Epochs (Temperature {temp})')
#     plt.legend()
#     plt.savefig(f'MovieTrain_f1_score_over_epochs_T{temp}.png')

#     all_preds, all_labels = [], []
#     model.eval()
#     with torch.no_grad():
#         for batch in tqdm(test_loader):
#             input_ids = batch['input_ids'].to(device)
#             attention_mask = batch['attention_mask'].to(device)
#             labels = batch['labels'].to(device)

#             outputs = model(input_ids, attention_mask=attention_mask)
#             logits = outputs.logits
#             preds = torch.argmax(logits, dim=1).cpu().numpy()
#             all_preds.extend(preds)
#             all_labels.extend(labels.cpu().numpy())

#     results_df = test_df_gender_age.copy()
#     results_df = results_df.reset_index(drop=True)
#     results_df['predictions'] = all_preds

#     gender_metrics = calculate_fairness_metrics(results_df, 'gender')
#     age_group_metrics = calculate_fairness_metrics(results_df, 'age')

#     gender_metrics_df = pd.DataFrame(gender_metrics).T
#     age_group_metrics_df = pd.DataFrame(age_group_metrics).T

#     # Print the metrics
#     print(f"\nGender Fairness Metrics for Temperature {temp}:")
#     print(gender_metrics_df)

#     print(f"\nAge Group Fairness Metrics for Temperature {temp}:")
#     print(age_group_metrics_df)

#     gender_metrics_df.to_csv(f'gender_fairness_metrics_T{temp}.csv', index=True)
#     age_group_metrics_df.to_csv(f'age_group_fairness_metrics_T{temp}.csv', index=True)




# #BEST

# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, f1_score
# from transformers import BertForSequenceClassification, AutoTokenizer, AdamW
# from torch.utils.data import DataLoader
# from datasets import Dataset, DatasetDict
# from tqdm import tqdm
# import torch
# import matplotlib.pyplot as plt

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print('------{}------'.format(device))

# df = pd.read_csv('arize-ai:movie_reviews_with_context_drift.csv')
# df = df[['text', 'age', 'gender', 'label']]

# # gender and label to binary (0 & 1)
# label_encoder = LabelEncoder()
# df['gender'] = label_encoder.fit_transform(df['gender'])
# df['label'] = label_encoder.fit_transform(df['label'])

# df['age'] = df['age'].astype(str)

# # concatenating age, gender, and text columns into combined_text
# df['combined_text'] = df['age'] + ' ' + df['gender'].astype(str) + ' ' + df['text']

# df = df.drop(columns=['text', 'gender', 'age'])

# # Define temperatures and corresponding random seeds
# temperatures = range(1, 11)
# random_seeds = [20, 40, 60, 80, 100]

# # Prepare the text file to save the evaluation info
# with open('evaluation_info.txt', 'w') as f:
#     f.write("Evaluation Results for Each Temperature\n")
#     f.write("="*50 + "\n\n")

#     for i, temp in enumerate(temperatures):
#         print(f"Training with temperature: {temp}")

#         # Set the random seed
#         random_seed = random_seeds[i % len(random_seeds)]
#         torch.manual_seed(random_seed)

#         train_df, test_df = train_test_split(df, test_size=0.2, random_state=random_seed)
#         train_df, val_df = train_test_split(train_df, test_size=0.25, random_state=random_seed)

#         # Hugging Face 'DatasetDict'
#         dataset = DatasetDict({
#             'train': Dataset.from_pandas(train_df.reset_index(drop=True)),
#             'validation': Dataset.from_pandas(val_df.reset_index(drop=True)),
#             'test': Dataset.from_pandas(test_df.reset_index(drop=True))
#         })

#         tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')

#         def tokenize_function(examples):
#             return tokenizer(examples['combined_text'], padding='max_length', truncation=True)

#         # Tokenize the whole datasets
#         tokenized_datasets = dataset.map(tokenize_function, batched=True)
#         tokenized_datasets = tokenized_datasets.remove_columns(['combined_text'])

#         def collate_fn(batch):
#             return {
#                 'input_ids': torch.stack([torch.tensor(x['input_ids']) for x in batch]),
#                 'attention_mask': torch.stack([torch.tensor(x['attention_mask']) for x in batch]),
#                 'labels': torch.tensor([x['label'] for x in batch])
#             }

#         train_loader = DataLoader(tokenized_datasets['train'], batch_size=8, shuffle=True, collate_fn=collate_fn)
#         val_loader = DataLoader(tokenized_datasets['validation'], batch_size=8, shuffle=False, collate_fn=collate_fn)
#         test_loader = DataLoader(tokenized_datasets['test'], batch_size=8, shuffle=False, collate_fn=collate_fn)

#         def train_epoch(model, data_loader, optimizer, device):
#             model.train()
#             total_loss = 0
#             all_labels = []
#             all_preds = []
            
#             for batch in tqdm(data_loader):
#                 optimizer.zero_grad()
                
#                 input_ids = batch['input_ids'].to(device)
#                 attention_mask = batch['attention_mask'].to(device)
#                 labels = batch['labels'].to(device)
                
#                 outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
#                 loss = outputs.loss
#                 logits = outputs.logits
                
#                 loss.backward()
#                 optimizer.step()
                
#                 total_loss += loss.item()
                
#                 preds = torch.argmax(logits, dim=1).detach().cpu().numpy()
#                 all_labels.extend(labels.cpu().numpy())
#                 all_preds.extend(preds)
            
#             avg_loss = total_loss / len(data_loader)
#             accuracy = accuracy_score(all_labels, all_preds)
#             f1 = f1_score(all_labels, all_preds, average='weighted')
            
#             return avg_loss, accuracy, f1

#         def eval_model(model, data_loader, device):
#             model.eval()
#             total_loss = 0
#             all_labels = []
#             all_preds = []
            
#             with torch.no_grad():
#                 for batch in tqdm(data_loader):
#                     input_ids = batch['input_ids'].to(device)
#                     attention_mask = batch['attention_mask'].to(device)
#                     labels = batch['labels'].to(device)
                    
#                     outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
#                     loss = outputs.loss
#                     logits = outputs.logits
                    
#                     total_loss += loss.item()
                    
#                     preds = torch.argmax(logits, dim=1).cpu().numpy()
#                     all_labels.extend(labels.cpu().numpy())
#                     all_preds.extend(preds)
            
#             avg_loss = total_loss / len(data_loader)
#             accuracy = accuracy_score(all_labels, all_preds)
#             f1 = f1_score(all_labels, all_preds, average='weighted')
            
#             return avg_loss, accuracy, f1

#         train_losses, val_losses = [], []
#         train_accuracies, val_accuracies = [], []
#         train_f1s, val_f1s = [], []

#         model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=len(label_encoder.classes_))
#         optimizer = AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
#         model.to(device)

#         num_epochs = 3
#         for epoch in range(num_epochs):
#             print(f"Epoch {epoch + 1}/{num_epochs}")
#             train_loss, train_accuracy, train_f1 = train_epoch(model, train_loader, optimizer, device)
#             print(f"Train loss: {train_loss}, accuracy: {train_accuracy}, F1 score: {train_f1}")
            
#             val_loss, val_accuracy, val_f1 = eval_model(model, val_loader, device)
#             print(f"Validation loss: {val_loss}, accuracy: {val_accuracy}, F1 score: {val_f1}")

#             train_losses.append(train_loss)
#             val_losses.append(val_loss)
#             train_accuracies.append(train_accuracy)
#             val_accuracies.append(val_accuracy)
#             train_f1s.append(train_f1)
#             val_f1s.append(val_f1)

#         model.save_pretrained(f'Movie_Bert_Model_T{temp}')
#         tokenizer.save_pretrained(f'Movie_Bert_Tokenizer_T{temp}')

#         test_loss, test_accuracy, test_f1 = eval_model(model, test_loader, device)
#         print(f"Test loss: {test_loss}, accuracy: {test_accuracy}, F1 score: {test_f1}")

#         # Save the evaluation information for this temperature to the text file
#         f.write(f"Temperature: {temp}\n")
#         f.write(f"Test Loss: {test_loss}\n")
#         f.write(f"Test Accuracy: {test_accuracy}\n")
#         f.write(f"Test F1 Score: {test_f1}\n")
#         f.write("-" * 50 + "\n")

#         epochs = range(1, num_epochs + 1)

#         # Create subplots for loss, accuracy, and F1 score
#         fig, axs = plt.subplots(3, 1, figsize=(10, 15))

#         # Plot loss
#         axs[0].plot(epochs, train_losses, label='Train Loss')
#         axs[0].plot(epochs, val_losses, label='Validation Loss')
#         axs[0].set_xlabel('Epochs')
#         axs[0].set_ylabel('Loss')
#         axs[0].set_title(f'Loss over Epochs (Temperature {temp})')
#         axs[0].legend()

#         # Plot accuracy
#         axs[1].plot(epochs, train_accuracies, label='Train Accuracy')
#         axs[1].plot(epochs, val_accuracies, label='Validation Accuracy')
#         axs[1].set_xlabel('Epochs')
#         axs[1].set_ylabel('Accuracy')
#         axs[1].set_title(f'Accuracy over Epochs (Temperature {temp})')
#         axs[1].legend()

#         # Plot F1 score
#         axs[2].plot(epochs, train_f1s, label='Train F1 Score')
#         axs[2].plot(epochs, val_f1s, label='Validation F1 Score')
#         axs[2].set_xlabel('Epochs')
#         axs[2].set_ylabel('F1 Score')
#         axs[2].set_title(f'F1 Score over Epochs (Temperature {temp})')
#         axs[2].legend()

#         plt.tight_layout()
#         plt.savefig(f'MovieTrain_metrics_over_epochs_T{temp}.png')
#         plt.show()

#     f.close()


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score
from transformers import BertForSequenceClassification, DistilBertForSequenceClassification, AutoTokenizer, AdamW
from torch.utils.data import DataLoader
from datasets import Dataset, DatasetDict
from tqdm import tqdm
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f'Using device: {device}')

# Load dataset
df = pd.read_csv('arize-ai:movie_reviews_with_context_drift.csv')
df = df[['text', 'age', 'gender', 'label']]

# Encode gender and label to binary (0 & 1)
label_encoder = LabelEncoder()
df['gender'] = label_encoder.fit_transform(df['gender'])
df['label'] = label_encoder.fit_transform(df['label'])

df['age'] = df['age'].astype(str)

# Concatenate age, gender, and text columns into combined_text
df['combined_text'] = df['age'] + ' ' + df['gender'].astype(str) + ' ' + df['text']
df = df.drop(columns=['text', 'gender', 'age'])

# Split data into train, validation, and test sets
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
train_df, val_df = train_test_split(train_df, test_size=0.25, random_state=42)

# Hugging Face 'DatasetDict'
dataset = DatasetDict({
    'train': Dataset.from_pandas(train_df.reset_index(drop=True)),
    'validation': Dataset.from_pandas(val_df.reset_index(drop=True)),
    'test': Dataset.from_pandas(test_df.reset_index(drop=True))
})

# Load BERT and DistilBERT models
teacher_model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=len(label_encoder.classes_))
student_model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=len(label_encoder.classes_))

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')

def tokenize_function(examples):
    return tokenizer(examples['combined_text'], padding='max_length', truncation=True)

# Tokenize the whole datasets
tokenized_datasets = dataset.map(tokenize_function, batched=True)
tokenized_datasets = tokenized_datasets.remove_columns(['combined_text'])

def collate_fn(batch):
    return {
        'input_ids': torch.stack([torch.tensor(x['input_ids']) for x in batch]),
        'attention_mask': torch.stack([torch.tensor(x['attention_mask']) for x in batch]),
        'labels': torch.tensor([x['label'] for x in batch])
    }

# DataLoader for train, validation, and test sets
train_loader = DataLoader(tokenized_datasets['train'], batch_size=8, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(tokenized_datasets['validation'], batch_size=8, shuffle=False, collate_fn=collate_fn)
test_loader = DataLoader(tokenized_datasets['test'], batch_size=8, shuffle=False, collate_fn=collate_fn)

# Knowledge distillation loss (KL Divergence)
class DistillationLoss(nn.Module):
    def __init__(self, temperature=2.0, alpha=0.5):
        super(DistillationLoss, self).__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.kl_loss = nn.KLDivLoss(reduction="batchmean")
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, student_logits, teacher_logits, labels):
        # Cross-entropy loss with true labels
        ce_loss = self.ce_loss(student_logits, labels)

        # Knowledge distillation loss using teacher's soft predictions
        student_soft_logits = torch.log_softmax(student_logits / self.temperature, dim=1)
        teacher_soft_logits = torch.softmax(teacher_logits / self.temperature, dim=1)
        kd_loss = self.kl_loss(student_soft_logits, teacher_soft_logits) * (self.temperature ** 2)

        # Combine both losses
        total_loss = (1 - self.alpha) * ce_loss + self.alpha * kd_loss
        return total_loss

# Define eval_model function
def eval_model(model, data_loader, device):
    model.eval()  # Put model in evaluation mode
    total_loss = 0
    all_labels = []
    all_preds = []

    with torch.no_grad():  # Disable gradient calculation for faster evaluation
        for batch in tqdm(data_loader):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits

            # Calculate loss
            loss = nn.CrossEntropyLoss()(logits, labels)
            total_loss += loss.item()

            # Get predictions and collect labels and predictions for accuracy/f1 calculation
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds)

    avg_loss = total_loss / len(data_loader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')

    return avg_loss, accuracy, f1

# Set optimizer
optimizer = AdamW(student_model.parameters(), lr=5e-5, weight_decay=0.01)

# Loop through different temperature settings (1 to 11)
temperatures = range(1, 12)  # Temperatures from 1 to 11

# Prepare the text file to save the evaluation info
with open('distilbert_kd_evaluation_info.txt', 'w') as f:
    f.write("Evaluation Results for Each Temperature (DistilBERT + Knowledge Distillation)\n")
    f.write("=" * 50 + "\n\n")

    for temp in temperatures:
        print(f"Training with temperature: {temp}")

        # Update the loss function with the current temperature
        distillation_loss = DistillationLoss(temperature=temp, alpha=0.5)

        train_losses = []
        val_losses = []
        train_accuracies = []
        val_accuracies = []
        train_f1s = []
        val_f1s = []

        student_model.to(device)
        teacher_model.to(device)  # Teacher model on the same device

        num_epochs = 3
        for epoch in range(num_epochs):
            print(f"Epoch {epoch + 1}/{num_epochs}")
            student_model.train()
            teacher_model.eval()

            total_loss = 0
            all_labels = []
            all_preds = []

            # Training loop
            for batch in tqdm(train_loader):
                optimizer.zero_grad()

                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)

                # Get teacher and student outputs
                with torch.no_grad():
                    teacher_outputs = teacher_model(input_ids, attention_mask=attention_mask)
                student_outputs = student_model(input_ids, attention_mask=attention_mask)

                # Compute distillation loss
                loss = distillation_loss(student_outputs.logits, teacher_outputs.logits, labels)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

                preds = torch.argmax(student_outputs.logits, dim=1).detach().cpu().numpy()
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(preds)

            avg_loss = total_loss / len(train_loader)
            accuracy = accuracy_score(all_labels, all_preds)
            f1 = f1_score(all_labels, all_preds, average='weighted')

            print(f"Train loss: {avg_loss}, accuracy: {accuracy}, F1 score: {f1}")

            val_loss, val_accuracy, val_f1 = eval_model(student_model, val_loader, device)
            print(f"Validation loss: {val_loss}, accuracy: {val_accuracy}, F1 score: {val_f1}")

            # Save metrics for plotting
            train_losses.append(avg_loss)
            val_losses.append(val_loss)
            train_accuracies.append(accuracy)
            val_accuracies.append(val_accuracy)
            train_f1s.append(f1)
            val_f1s.append(val_f1)

            # Save the model and tokenizer after each epoch
            student_model.save_pretrained(f'DistilBert_KD_Model_T{temp}_epoch{epoch+1}')
            tokenizer.save_pretrained(f'DistilBert_KD_Tokenizer_T{temp}_epoch{epoch+1}')

            # Save evaluation information for this epoch
            f.write(f"Temperature: {temp}, Epoch: {epoch+1}\n")
            f.write(f"Train Loss: {avg_loss}, Train Accuracy: {accuracy}, Train F1: {f1}\n")
            f.write(f"Validation Loss: {val_loss}, Validation Accuracy: {val_accuracy}, Validation F1: {val_f1}\n")
            f.write("-" * 50 + "\n")

        # Plotting metrics
        epochs = range(1, num_epochs + 1)

        fig, axs = plt.subplots(3, 1, figsize=(10, 15))

        # Plot loss
        axs[0].plot(epochs, train_losses, label='Train Loss')
        axs[0].plot(epochs, val_losses, label='Validation Loss')
        axs[0].set_xlabel('Epochs')
        axs[0].set_ylabel('Loss')
        axs[0].set_title(f'Loss over Epochs (Temperature {temp})')
        axs[0].legend()

        # Plot accuracy
        axs[1].plot(epochs, train_accuracies, label='Train Accuracy')
        axs[1].plot(epochs, val_accuracies, label='Validation Accuracy')
        axs[1].set_xlabel('Epochs')
        axs[1].set_ylabel('Accuracy')
        axs[1].set_title(f'Accuracy over Epochs (Temperature {temp})')
        axs[1].legend()

        # Plot F1 score
        axs[2].plot(epochs, train_f1s, label='Train F1 Score')
        axs[2].plot(epochs, val_f1s, label='Validation F1 Score')
        axs[2].set_xlabel('Epochs')
        axs[2].set_ylabel('F1 Score')
        axs[2].set_title(f'F1 Score over Epochs (Temperature {temp})')
        axs[2].legend()

        plt.tight_layout()
        plt.savefig(f'DistilBert_KD_metrics_over_epochs_T{temp}.png')
        plt.show()

    f.write("=" * 50 + "\n")

# Final test evaluation (with the last model trained)
test_loss, test_accuracy, test_f1 = eval_model(student_model, test_loader, device)
print(f"Test loss: {test_loss}, accuracy: {test_accuracy}, F1 score: {test_f1}")

# Save the evaluation information for test results
f.write(f"Final Test Evaluation\n")
f.write(f"Test Loss: {test_loss}, Test Accuracy: {test_accuracy}, Test F1 Score: {test_f1}\n")
f.write("=" * 50 + "\n")

# Close the evaluation file
f.close()
