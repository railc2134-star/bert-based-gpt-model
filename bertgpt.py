import torch
import torch.nn as nn 
from transformers  import BertTokenizer
from datasets import load_dataset
import random
hellos = ["Hi", "Hello", "Hey", "Greetings", "Bonjour", "Salam", "Hey there", "Good morning"]
responses = ["Hello!", "Hi! How can I help?", "Hey! Nice to see you.", "Greetings! What's on your mind?"]
dataset = []
for _ in range(5000):
    u = random.choice(hellos)
    r = random.choice(responses) 
    line = f"[CLS] {u} [SEP] {r} [SEP]"
    dataset.append(line)

with open("greetings_dataset.txt", "w") as f:
    f.write("\n".join(dataset))
Y=[]
dataset = [s.split() for s in dataset]
for i in dataset:
    Y.append(i)
Y_2=[Y[i][1:len(Y[i])]for i in range(5000)]
X=[Y[i][0:len(Y[i])-1]for i in range(5000)]

tokenizer=BertTokenizer.from_pretrained('bert-base-uncased')
print(len(tokenizer))
encoder = tokenizer (
    X ,
    is_split_into_words=True,
    padding='max_length',
    truncation=True,
    max_length=128,
    return_tensors='pt'
)
inpute_X=encoder['input_ids']
mask_X=encoder['attention_mask']
encoder2 = tokenizer (
    Y_2 ,
    is_split_into_words=True,
    padding='max_length',
    truncation=True,
    max_length=128,
    return_tensors='pt'
)
inpute_Y=encoder2['input_ids']
mask_Y=encoder2['attention_mask']
print(inpute_X.shape)
print(inpute_Y.shape)
class decoder (nn.Module):
    def __init__(self,embad_size=768,num_head=12,max_vocab=128,off_ouput=3072 ):
        super().__init__()
        self.head=nn.MultiheadAttention(embad_size,num_head,batch_first=True)
        self.agent=nn.Linear(embad_size,off_ouput)
        self.dropout=nn.Dropout(0.3)
        self.boss=nn.Linear(off_ouput,embad_size)
        self.norm1=nn.LayerNorm(embad_size)
        self.norm2=nn.LayerNorm(embad_size)
    def forward(self,x,mask):
        original=x
        x,_=self.head(x,x,x,attn_mask=mask)
        x=self.norm1(x+original)
        linear=self.dropout(nn.functional.gelu(self.agent(x)))
        linear=self.boss(linear)
        x=self.norm2(linear+x)
        return x
class the_stack(nn.Module):
    def __init__(self,embad_size=768,num_head=12,vocab_size=len(tokenizer),max_vocab=128,off_ouput=3072,n_layers=12 ):
        super().__init__()
        self.embading=nn.Embedding(vocab_size,embad_size)
        self.gps=nn.Parameter(torch.randn(1,128,embad_size))
        self.floors=nn.ModuleList([
        decoder(embad_size, num_head, off_ouput) for _ in range(n_layers)
        ])
        self.boss2 = nn.Linear(embad_size, vocab_size)
    def forward(self,x):
        mask = torch.triu(torch.ones(128, 128), diagonal=1).bool().to(x.device)
        x = self.embading(x) + self.gps
        for floor in self.floors:
            x = floor(x, mask)
        x = self.boss2(x)
        return x
brain=the_stack()
creation=nn.CrossEntropyLoss()
edit=torch.optim.Adam(brain.parameters(),lr=0.0001)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
brain.to(device)
inpute_X = inpute_X.to(device)
inpute_Y = inpute_Y.to(device)
batch_size = 64
k=6
if k==4:
    for epoch in range(175):
        total_loss = 0
        
        for i in range(0, len(inpute_X), batch_size):
            batch_X = inpute_X[i : i + batch_size]
            batch_Y = inpute_Y[i : i + batch_size]
            edit.zero_grad()
            output = brain(batch_X)
            flat_output = output.view(-1, output.size(-1)) 
            flat_Y = batch_Y.view(-1)
            loss = creation(flat_output, flat_Y)
            loss.backward()
            edit.step()
            total_loss += loss.item()
        
        avg_loss = total_loss / (len(inpute_X) / batch_size)
        print(f"Epoch {epoch} | Avg Loss: {avg_loss:.4f}")
        torch.save(brain.state_dict(), 'bertdecoder.pth')
        print(f"brain saved suss")
else:
    brain.load_state_dict(torch.load('bertdecoder.pth', map_location=torch.device('cpu')))
    brain.eval()
    test_input = tokenizer("how are you", 
                       padding='max_length', 
                       max_length=128, 
                       return_tensors="pt")['input_ids'].to(device)
    with torch.no_grad():
        pred = brain(test_input)
        next_word_id = torch.argmax(pred[0, -1, :])
        print(f"Predicted next token ID: {next_word_id}")
        print(f"Predicted word: {tokenizer.decode(next_word_id)}")