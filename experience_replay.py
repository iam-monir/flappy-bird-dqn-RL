from collections import deque
import random


class ReplayMemory:
    # FIFO queue - experience replay
    def __init__(self, maxlen, seed=None):
        self.memory = deque([], maxlen=maxlen)

        # seed দিলে sampling পুনরুৎপাদনযোগ্য হবে
        if seed is not None:
            random.seed(seed)

    def append(self, new_exp):
        self.memory.append(new_exp)

    def sample(self, sample_size):
        return random.sample(self.memory, sample_size)

    # বর্তমান buffer size
    def __len__(self):
        return len(self.memory)
