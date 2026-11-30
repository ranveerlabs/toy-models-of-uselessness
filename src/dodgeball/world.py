import pygame
import random
import math

pygame.init()
screen=pygame.display.set_mode((500,500))
clk=pygame.time.Clock()

class Ball:
    def __init__(self):
        self.x=250
        self.y=250
        self.vx=0
        self.vy=0
        self.ay=0
        self.ax=0
        self.radius=10
        self.color=(255, 225, 255)

class Enemies:
    def __init__(self,color):
        self.bx=random.randint(10,490)
        self.by=random.randint(10,490)
        self.bvx=0
        self.bvy=0
        self.radius=8
        self.color=color

class Game:
    def __init__(self):
        self.RADIUS = 8
        self.E=0.8
        self.DRAG=1.0
        self.record=0
        self.score=0
        self.running = True
        self.ball=Ball()
        self.enemies=[Enemies((165, 195, 245)), Enemies((170, 230, 195)), Enemies((250, 230, 160))]

    def observe(self):
        offsets=[]
        for enemy in self.enemies:
            dy=enemy.by-self.ball.y
            dx=enemy.bx-self.ball.x
            offsets.append([dx,dy])
        return offsets


    def movement(self):
        for enemy in self.enemies:
            self.dx=self.ball.x-enemy.bx #distance to player on the x axis
            self.dy=self.ball.y-enemy.by #distance to player on the y axis
            self.distance=math.hypot(self.dx,self.dy) #straight line distance to ball (normalized)
            self.vdx=self.dx/self.distance*500
            self.vdy=self.dy/self.distance*500
            enemy.bvx+=(self.vdx-enemy.bvx)*1.5*self.DT
            enemy.bvy+=(self.vdy-enemy.bvy)*1.5*self.DT
            enemy.by+=enemy.bvy*self.DT
            enemy.bx+=enemy.bvx*self.DT

        self.ball.vx += self.ball.ax * self.DT
        self.ball.vy += self.ball.ay * self.DT
        self.ball.x += self.ball.vx * self.DT
        self.ball.y += self.ball.vy * self.DT
        self.ball.vx*=max(0,1-self.DRAG*self.DT)
        self.ball.vy*=max(0,1-self.DRAG*self.DT)

    def bounce(self):
        if self.ball.x>=490:
            self.ball.x=2*(490) -self.ball.x 
            self.ball.vx*=-self.E
        if self.ball.x<=self.ball.radius:
            self.ball.x=2*self.ball.radius-self.ball.x
            self.ball.vx*=-self.E
        if self.ball.y>=490:
            self.ball.y=2*(490) -self.ball.y
            self.ball.vy*=-self.E
        if self.ball.y<=self.ball.radius:
            self.ball.y=2*self.ball.radius-self.ball.y
            self.ball.vy*=-self.E

        for enemy in self.enemies:
            if enemy.bx>=490:
                enemy.bx=2*(490) -enemy.bx 
                enemy.bvx*=-self.E
            if enemy.bx<=enemy.radius:
                enemy.bx=2*enemy.radius-enemy.bx
                enemy.bvx*=-self.E
            if enemy.by>=490:
                enemy.by=2*(490) -enemy.by
                enemy.bvy*=-self.E
            if enemy.by<=enemy.radius:
                enemy.by=2*enemy.radius-enemy.by
                enemy.bvy*=-self.E

    def collide(self):
        for enemy in self.enemies:
            if math.hypot(self.ball.x-enemy.bx,self.ball.y-enemy.by) <self.ball.radius+enemy.radius:
                print('collision at frame',self.score)
                self.record+=1
        if self.score>=750:
            self.running=False
            return

    def advance(self,action):

        if self.running:

            self.DT = clk.tick(60) / 1000.0
            self.ball.ax,self.ball.ay=action
            self.score+=1

            self.movement()
            self.bounce()
            self.collide()

            screen.fill((0, 0, 0))
            pygame.draw.circle(screen, (255, 225, 255), (int(self.ball.x), int(self.ball.y)), self.ball.radius)
            pygame.draw.rect(screen, (255, 255, 255), (0, 0, 500, 500), 2)
            pygame.draw.circle(screen, (255, 0, 0), (int(self.enemies[0].bx), int(self.enemies[0].by)), 8)
            pygame.draw.circle(screen, (0, 0, 255), (int(self.enemies[1].bx), int(self.enemies[1].by)), 8)
            pygame.draw.circle(screen, (0, 255, 0), (int(self.enemies[2].bx), int(self.enemies[2].by)), 8)
            pygame.display.flip()