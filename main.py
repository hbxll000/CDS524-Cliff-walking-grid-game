
import pygame
import numpy as np
import random
import sys
import time

MAP = [
    "............",
    "..CCC.CCC...",
    "...C.C.C....",
    "SCCCC.CCCCCG",
]
def parse_map(map_lines):
    rows = len(map_lines)
    cols = len(map_lines[0])
    cliff = set()
    start = None
    goal = None

    for r, line in enumerate(map_lines):
        if len(line) != cols:
            raise ValueError("All MAP rows must have the same length.")
        for c, ch in enumerate(line):
            if ch == "C":
                cliff.add((r, c))
            elif ch == "S":
                if start is not None:
                    raise ValueError("MAP must contain exactly one S.")
                start = (r, c)
            elif ch == "G":
                if goal is not None:
                    raise ValueError("MAP must contain exactly one G.")
                goal = (r, c)

    if start is None or goal is None:
        raise ValueError("MAP must contain one S and one G.")
    if start in cliff or goal in cliff:
        raise ValueError("S/G cannot be on a cliff cell.")

    return rows, cols, start, goal, cliff

ROWS, COLS, START, GOAL, CLIFF = parse_map(MAP)

# -------------------------
# 2) RL settings
# -------------------------
ALPHA = 0.1
GAMMA = 0.95
EPS_START = 1.0
EPS_DECAY = 0.995
EPS_MIN = 0.05
MAX_STEPS = 200

ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT"]
ACTION_DELTAS = {
    0: (-1, 0),
    1: ( 1, 0),
    2: ( 0,-1),
    3: ( 0, 1),
}

STEP_PENALTY = -1
GOAL_REWARD = 10
CLIFF_PENALTY = -50

def state_id(pos):
    r, c = pos
    return r * COLS + c

def in_bounds(r, c):
    return 0 <= r < ROWS and 0 <= c < COLS

class CliffEnv:
    def __init__(self):
        self.agent = START

    def reset(self):
        self.agent = START
        return state_id(self.agent)

    def step(self, action):
        r, c = self.agent
        dr, dc = ACTION_DELTAS[action]
        r2, c2 = r + dr, c + dc

        # boundary check
        if not in_bounds(r2, c2):
            r2, c2 = r, c

        new_pos = (r2, c2)

        reward = STEP_PENALTY
        done = False
        event = "step"

        if new_pos in CLIFF:
            reward = CLIFF_PENALTY
            done = True
            event = "cliff"
            self.agent = START  # reset position (episode ends anyway)
            return state_id(self.agent), reward, done, event

        if new_pos == GOAL:
            reward = GOAL_REWARD
            done = True
            event = "goal"
            self.agent = new_pos
            return state_id(self.agent), reward, done, event

        self.agent = new_pos
        return state_id(self.agent), reward, done, event

def epsilon_greedy(Q, s, eps):
    if random.random() < eps:
        return random.randint(0, 3)
    max_q = np.max(Q[s])
    best = np.where(Q[s] == max_q)[0]
    return int(np.random.choice(best))

def train(env, Q, episodes, eps):
    """Train Q-learning for a number of episodes. Returns updated epsilon and stats."""
    success = 0
    total_return = 0.0

    for _ in range(episodes):
        s = env.reset()
        ep_ret = 0.0

        for _t in range(MAX_STEPS):
            a = epsilon_greedy(Q, s, eps)
            s2, r, done, event = env.step(a)

            td_target = r + GAMMA * np.max(Q[s2])
            Q[s, a] += ALPHA * (td_target - Q[s, a])

            s = s2
            ep_ret += r

            if done:
                if event == "goal":
                    success += 1
                break

        total_return += ep_ret
        eps = max(EPS_MIN, eps * EPS_DECAY)

    return eps, success / episodes, total_return / episodes

def greedy_step(env, Q, state):
    """One greedy step (for demo or manual stepping)."""
    max_q = np.max(Q[state])
    best = np.where(Q[state] == max_q)[0]
    a = int(np.random.choice(best))
    s2, r, done, event = env.step(a)
    return a, s2, r, done, event

# -------------------------
# 3) Pygame UI
# -------------------------
CELL = 60
PANEL_H = 190
W = COLS * CELL
H = ROWS * CELL + PANEL_H

pygame.init()
screen = pygame.display.set_mode((W, H))
pygame.display.set_caption("Cliff Walking (Custom Hole Map) - Q-learning")
clock = pygame.time.Clock()

font_big = pygame.font.SysFont(None, 44)
font = pygame.fontSysFont(None, 26) if hasattr(pygame.font, "fontSysFont") else pygame.font.SysFont(None, 26)

WHITE = (255, 255, 255)
GRID = (180, 180, 180)
SAFE = (230, 230, 230)
BLACK = (30, 30, 30)
GREEN = (80, 180, 80)
BLUE = (80, 120, 220)
RED = (220, 80, 80)
DARK = (40, 40, 40)

def draw_grid(agent_pos):
    for r in range(ROWS):
        for c in range(COLS):
            rect = pygame.Rect(c * CELL, r * CELL, CELL, CELL)

            if (r, c) in CLIFF:
                pygame.draw.rect(screen, BLACK, rect)
            elif (r, c) == START:
                pygame.draw.rect(screen, GREEN, rect)
            elif (r, c) == GOAL:
                pygame.draw.rect(screen, BLUE, rect)
            else:
                pygame.draw.rect(screen, SAFE, rect)

            pygame.draw.rect(screen, GRID, rect, 1)

    sr, sc = START
    gr, gc = GOAL
    screen.blit(font.render("S", True, DARK), (sc * CELL + 8, sr * CELL + 6))
    screen.blit(font.render("G", True, WHITE), (gc * CELL + 8, gr * CELL + 6))

    ar, ac = agent_pos
    pygame.draw.circle(screen, RED, (ac * CELL + CELL // 2, ar * CELL + CELL // 2), 14)

def draw_panel(lines):
    panel = pygame.Rect(0, ROWS * CELL, W, PANEL_H)
    pygame.draw.rect(screen, (245, 245, 245), panel)
    pygame.draw.line(screen, GRID, (0, ROWS * CELL), (W, ROWS * CELL), 2)

    y = ROWS * CELL + 10
    for text in lines:
        screen.blit(font.render(text, True, DARK), (10, y))
        y += 26

def start_screen():
    while True:
        clock.tick(30)
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE:
                    return
                if e.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()

        screen.fill(WHITE)
        title = font_big.render("Cliff Walking (Custom Map) - Q-learning", True, DARK)
        screen.blit(title, (30, 35))

        rules = [
            "Goal: Start at S, reach G, avoid Cliff (black cells).",
            f"Rewards: step {STEP_PENALTY}, goal +{GOAL_REWARD}, cliff {CLIFF_PENALTY} (episode ends).",
            "Controls (numeric keys to avoid IME issues):",
            "  [1] Train 1000 episodes   [2] Demo toggle (auto-run greedy)",
            "  [3] Reset episode         [SPACE] Step once (idle only)",
            "  [4] Save Q-table          [5] Load Q-table",
            "  [ESC] Quit",
            "",
            "Press SPACE to start.",
        ]
        y = 110
        for line in rules:
            screen.blit(font.render(line, True, DARK), (30, y))
            y += 28

        pygame.display.flip()

def main():
    env = CliffEnv()
    Q = np.zeros((ROWS * COLS, 4), dtype=float)
    epsilon = EPS_START

    # cumulative training counter
    total_episodes = 0

    state = env.reset()
    step_i = 0
    last_action = None
    last_reward = None
    last_event = "start"

    mode = "idle"  # idle / demo

    start_screen()

    while True:
        clock.tick(20)

        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()

                # [3] reset
                if e.key == pygame.K_3:
                    state = env.reset()
                    step_i = 0
                    last_action = None
                    last_reward = None
                    last_event = "reset"
                    mode = "idle"

                # [1] train 1000 episodes
                if e.key == pygame.K_1:
                    epsilon, succ_rate, avg_ret = train(env, Q, episodes=1000, eps=epsilon)
                    total_episodes += 1000
                    last_event = (
                        f"trained +1000 (total={total_episodes}) "
                        f"| succ={succ_rate:.2f} | avgRet={avg_ret:.1f}"
                    )

                # [2] toggle demo
                if e.key == pygame.K_2:
                    mode = "demo" if mode != "demo" else "idle"
                    last_event = f"mode={mode}"

                # [4] save Q
                if e.key == pygame.K_4:
                    np.save("Q_table.npy", Q)
                    last_event = f"saved: Q_table.npy (total={total_episodes})"

                # [5] load Q
                if e.key == pygame.K_5:
                    try:
                        Q = np.load("Q_table.npy")
                        last_event = f"loaded: Q_table.npy (total={total_episodes})"
                    except Exception as ex:
                        last_event = f"load failed: {ex}"

                # SPACE: step once (idle only)
                if e.key == pygame.K_SPACE and mode == "idle":
                    a, s2, r, done, event = greedy_step(env, Q, state)
                    last_action = a
                    last_reward = r
                    last_event = event

                    step_i += 1
                    state = s2

                    if done:
                        time.sleep(0.15)
                        state = env.reset()
                        step_i = 0

        # demo mode: auto-run greedy
        if mode == "demo":
            a, s2, r, done, event = greedy_step(env, Q, state)
            last_action = a
            last_reward = r
            last_event = event

            step_i += 1
            state = s2

            if done:
                time.sleep(0.4)
                state = env.reset()
                step_i = 0

        # draw frame
        screen.fill(WHITE)
        draw_grid(env.agent)

        lines = [
            f"Map size: {ROWS}x{COLS}  |  Mode: {mode}  |  Epsilon: {epsilon:.3f}",
            f"Total Episodes Trained: {total_episodes}",
            f"Step: {step_i}  |  Last Action: {ACTIONS[last_action] if last_action is not None else '-'}",
            f"Last Reward: {last_reward if last_reward is not None else '-'}  |  Event: {last_event}",
            "Keys: [1]=Train1000  [2]=Demo  [3]=Reset  [4]=Save  [5]=Load  [SPACE]=StepOnce  [ESC]=Quit",
            "Tip: Press [1] multiple times for better performance (e.g., 3000-8000 episodes).",
        ]
        draw_panel(lines)
        pygame.display.flip()

if __name__ == "__main__":
    main()