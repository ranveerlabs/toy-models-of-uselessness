import pygame
from pathlib import Path
from dodgeball import world,model

def modelstate(state): #flattened state for model input
    modelstate=[]
    for pair in state:
         for n in pair:
           modelstate.append(n)
    return modelstate

seed=0

def start():

    if Path('weights.pt').exists():
        model.load()
    
    while True:
        
        global seed
        seed+=1
        game=world.Game()
        
        while game.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    model.save()
                    pygame.quit()
                    return
            
            state=game.observe()
            frame=game.score
                  
            psuedoAction=model.provide(modelstate(state))
            action=model.teacher(state,frame)
            game.advance(psuedoAction)
            print('teacher move=',action, 'model move=', psuedoAction)

            flatstate=modelstate(state)
            target=model.teacher(state,frame)
            model.train(flatstate, target)
        
        else:
            model.save()
            print(f'end at game {seed}, collided {game.record}x')
