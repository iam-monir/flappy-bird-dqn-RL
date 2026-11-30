import gymnasium as gym
import flappy_bird_gymnasium  # noqa: F401
import pygame

# Environment তৈরি
env = gym.make("FlappyBird-v0", render_mode="human", use_lidar=False)
state, info = env.reset()
done = False

# PyGame keyboard চালু (Gym আগেই window তৈরি করেছে)
pygame.init()

while not done:
    action = 0  # 0 = flap নয়, 1 = flap

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            done = True
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE:
                action = 1  # flap

    state, reward, terminated, truncated, info = env.step(action)
    done = done or terminated or truncated
    # human mode এ step() নিজেই render করে, তাই env.render() লাগে না

env.close()
pygame.quit()
