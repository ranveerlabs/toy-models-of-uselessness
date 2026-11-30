import math
import torch
import random

torch.set_default_device('cpu')

net=torch.nn.Sequential(
        torch.nn.Linear(6,8),
        torch.nn.ReLU(),       
        torch.nn.Linear(8,2)
    )

optimizer=torch.optim.Adam(net.parameters(), lr=0.001)

def train(flatstate, target):
        
        optimizer.zero_grad()
        prediction=net(torch.tensor(flatstate, dtype=torch.float32))
        loss=torch.nn.functional.mse_loss(prediction,torch.tensor(target, dtype=torch.float32))
        loss.backward()
        optimizer.step()

def save():
    torch.save(net.state_dict(), 'weights.pt')

def load():
     net.load_state_dict(torch.load('weights.pt'))

def provide(flatstate):
     move=net(torch.tensor(flatstate, dtype=torch.float32))
     return move.tolist()

def teacher(state,frame):
    choice=[]
    map={
            99.8543:-500,
            -107.3442:500,
        }
    if frame<=50:
        return [random.randint(-50,50),random.randint(-350,-200)]
    else:
        closest = min(range(len(state)), key=lambda i: math.hypot(*state[i]))
        for coordinate in state[closest]:
            for key in map:
                if 0 <coordinate <=key or key < coordinate <=0:
                    choice.append(map[key])
                    break
            else:
                choice.append(0)
        return choice
    