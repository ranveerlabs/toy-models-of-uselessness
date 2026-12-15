import math
import torch
import random
import torch.nn.functional as F
from torch import nn

torch.set_default_device('cpu')

net=nn.Sequential(
        nn.Linear(6,8),
        nn.ReLU(),       
        nn.Linear(8,9)
    )

optimizer=torch.optim.Adam(net.parameters(), lr=0.001)
moves=[(x,y) for x in (-500,0,500) for y in (-500,0,500)]

def train(flatstate, target):
        
        optimizer.zero_grad()
        scores=net(torch.tensor(flatstate, dtype=torch.float32))
        targetIndex=moves.index(tuple(target))
        loss=F.cross_entropy(scores,torch.tensor(targetIndex,dtype=torch.long))
        loss.backward()
        optimizer.step()

def save():
    torch.save(net.state_dict(), 'weights.pt')

def load():
     net.load_state_dict(torch.load('weights.pt'))

def provide(flatstate):
    with torch.no_grad():
        scores=net(torch.tensor(flatstate,dtype=torch.float32))
    return moves[scores.argmax().item()]

def teacher(state,frame):
    choice=[]
    map={
            99.8543:-500,
            -107.3442:500,
        }
    closest = min(range(len(state)), key=lambda i: math.hypot(*state[i]))
    for coordinate in state[closest]:
        for key in map:
            if 0 <coordinate <=key or key < coordinate <=0:
                choice.append(map[key])
                break
        else:
             choice.append(0)
    return choice
