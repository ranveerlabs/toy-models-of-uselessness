from array import array
from math import exp, sin, tau
from random import Random

import pygame
import torch
from torch import nn
from pathlib import Path

ASSET_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = ASSET_DIR / 'weights.pt'
SAMPLE_RATE = 44100
SOUND_NAMES = ('kick', 'snare', 'hihat', 'clap')
BEAT_MS = 240
CONFIDENCE = 0.90


def drum_sounds():
    noise = Random(0)

    def kick(t):
        phase = tau * (48 * t + 3.6 * (1 - exp(-35 * t)))
        return sin(phase) * exp(-18 * t)

    def snare(t):
        return (0.8 * noise.uniform(-1, 1) + 0.2 * sin(tau * 180 * t)) * exp(-22 * t)

    def hat(t):
        return (noise.uniform(-1, 1) - noise.uniform(-1, 1)) * 0.4 * exp(-65 * t)

    def clap(t):
        envelope = sum(exp(-46 * (t - onset)) for onset in (0, 0.015, 0.03) if t >= onset)
        return noise.uniform(-1, 1) * envelope / 3

    sounds = []
    for voice, duration in ((kick, 0.32), (snare, 0.24), (hat, 0.10), (clap, 0.26)):
        length = int(SAMPLE_RATE * duration)
        samples = array('h')
        for i in range(length):
            fade = min(1, i / 32, (length - 1 - i) / 128)
            samples.append(int(23000 * fade * voice(i / SAMPLE_RATE)))
        sounds.append(pygame.mixer.Sound(buffer=samples))
    return sounds

class Dj(nn.Module):
    def __init__(self):
        super().__init__()
        self.soundEmbeds=nn.Embedding(4,8)
        self.posEmbeds=nn.Embedding(3,8)
        self.toQ=nn.Linear(8,4)
        self.toK=nn.Linear(8,4)
        self.toV=nn.Linear(8,4)
        self.out=nn.Linear(4,4)
        self.context_logits = nn.Embedding(4 ** 3, 4)
        nn.init.zeros_(self.context_logits.weight)

    def attn(self,q,k,v):
        scores=q@k.T
        weights=scores.softmax(dim=-1)
        return weights @ v

    def forward(self,sequence):
        sequence=torch.tensor(sequence)
        pos=torch.arange(len(sequence))
        x=self.soundEmbeds(sequence)+self.posEmbeds(pos)
        q=self.toQ(x[-1])
        k=self.toK(x)
        v=self.toV(x)
        mixed=self.attn(q,k,v)
        scores = self.out(mixed)
        if len(sequence) < 3:
            return scores
        # Each three-hit context can learn its own next-hit scores.
        context_id = 16 * sequence[0] + 4 * sequence[1] + sequence[2]
        return scores + self.context_logits(context_id)

    def learn(self, sequence, next_note, optimizer):
        loss = nn.functional.cross_entropy(self(sequence), torch.tensor(next_note))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def main():
    dj = Dj()
    if WEIGHTS_PATH.exists():
        weights = torch.load(WEIGHTS_PATH, map_location='cpu', weights_only=True)
        weights.setdefault('context_logits.weight', dj.context_logits.weight.detach())
        dj.load_state_dict(weights)
    optimizer = torch.optim.Adam([
        {'params': [param for name, param in dj.named_parameters() if name != 'context_logits.weight']},
        {'params': dj.context_logits.parameters(), 'lr': 0.025},
    ], lr=0.001)

    pygame.mixer.pre_init(SAMPLE_RATE, -16, 1, 512, allowedchanges=0)
    pygame.init()
    try:
        if pygame.mixer.get_init() is None:
            pygame.mixer.init(SAMPLE_RATE, -16, 1, 512, allowedchanges=0)
        sounds = drum_sounds()
        font = pygame.font.Font(None, 32)
        clock = pygame.time.Clock()
        screen = pygame.display.set_mode((500, 500))
        pygame.display.set_caption('')
        image = pygame.image.load(str(ASSET_DIR / 'dj.png')).convert_alpha()
        image = pygame.transform.smoothscale(image, (380, 380))
        notes = {pygame.K_w: 0, pygame.K_a: 1, pygame.K_s: 2, pygame.K_d: 3}
        phrase = []
        start_at = None
        next_beat = 0
        beat = 0
        reply = None

        def draw_label(text, y):
            label = font.render(text, True, (255, 255, 255))
            screen.blit(label, label.get_rect(center=(screen.get_width() // 2, y)))

        while True:
            clock.tick(30)
            now = pygame.time.get_ticks()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type != pygame.KEYDOWN or event.key not in notes:
                    continue

                note = notes[event.key]
                sounds[note].play()
                if reply is not None:
                    phrase.clear()
                phrase = (phrase + [note])[-4:]
                reply = None
                beat = 0
                start_at = now + 650 if len(phrase) == 4 else None
                next_beat = start_at

            if start_at is not None and now >= next_beat:
                index = beat % len(phrase)
                context = (phrase + phrase)[index + 1:index + 4]
                with torch.no_grad():
                    reply = dj(context).argmax().item()
                channel = sounds[reply].play()
                if channel is not None:
                    channel.set_volume(0.65)
                for _ in range(6):
                    dj.learn(context, phrase[index], optimizer)
                beat += 1
                next_beat = now + BEAT_MS
                if beat % len(phrase) == 0:
                    loop = phrase + phrase
                    with torch.no_grad():
                        mastered = all(
                            dj(loop[i + 1:i + 4]).softmax(dim=0)[target].item() >= CONFIDENCE
                            for i, target in enumerate(phrase)
                        )
                    if mastered:
                        torch.save(dj.state_dict(), WEIGHTS_PATH)
                        start_at = None

            screen.fill((25, 45, 60))
            screen.blit(image, image.get_rect(center=screen.get_rect().center))
            draw_label('w kick  a snare  s hihat  d clap', 24)
            if reply is None:
                status = f'play something {len(phrase)}/4'
            elif start_at is not None:
                status = f'learning how to {SOUND_NAMES[reply]}'
            else:
                status = 'loop learned! ez'
            draw_label(status, 200)
            pygame.display.flip()
    finally:
        pygame.quit()


if __name__ == '__main__':
    main()
