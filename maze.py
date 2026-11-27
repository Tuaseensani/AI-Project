"""
Maze Runner — Smart Warehouse Robot (Option A)
- Pygame-based grid game
- Player (blue) moves with arrow keys
- Robot (red) navigates using BFS / DFS / A* (Manhattan)
- Reflex: avoid traps
- Learning: learn player's choices at intersections to predict next move
- HUD shows path length and nodes explored for last search
"""

import pygame
import sys
import random
import math
from collections import deque, defaultdict
import heapq
import time

# --------- Config ----------
CELL_SIZE = 36
GRID_COLS = 16
GRID_ROWS = 12
WIDTH = CELL_SIZE * GRID_COLS
HEIGHT = CELL_SIZE * GRID_ROWS + 120  # extra space for HUD
FPS = 12

# Colors
WHITE = (245, 245, 245)
BLACK = (30, 30, 30)
GREY = (160, 160, 160)
BLUE = (50, 120, 230)       # player
RED = (220, 60, 60)         # robot
GREEN = (80, 200, 120)      # goal
ORANGE = (255, 140, 0)      # trap
YELLOW = (235, 220, 80)     # path highlight

# Search modes
MODE_ASTAR = "A* (Manhattan)"
MODE_BFS = "BFS"
MODE_DFS = "DFS"

# Reflex thresholds
REFLEX_AVOID_TRAP = True

# Learning: store counts of player's next direction at intersection coords
# key: (x,y) -> counts dict of directions
# directions as dx,dy tuples mapped to name strings
DIRS = {
    (0, 1): "R",
    (1, 0): "D",
    (0, -1): "L",
    (-1, 0): "U"
}
INV_DIRS = {v:k for k,v in DIRS.items()}

# --------------------------
# Utilities for grid
# --------------------------
def in_bounds(x, y):
    return 0 <= x < GRID_ROWS and 0 <= y < GRID_COLS

def neighbors(pos, grid):
    x,y = pos
    for dx, dy in [(0,1),(1,0),(0,-1),(-1,0)]:  # right, down, left, up
        nx, ny = x+dx, y+dy
        if in_bounds(nx, ny) and grid[nx][ny] != "X":
            yield (nx, ny)

# --------------------------
# Pathfinding: BFS / DFS / A*
# each returns (path_list, explored_nodes_count)
# path_list is list of positions from start to goal (inclusive)
# --------------------------
def bfs_search(grid, start, goal):
    q = deque([(start, [start])])
    visited = set([start])
    explored = 0
    while q:
        pos, path = q.popleft()
        explored += 1
        if pos == goal:
            return path, explored
        for nb in neighbors(pos, grid):
            if nb not in visited:
                visited.add(nb)
                q.append((nb, path + [nb]))
    return None, explored

def dfs_search(grid, start, goal, limit_nodes=10000):
    stack = [(start, [start])]
    visited = set()
    explored = 0
    while stack:
        pos, path = stack.pop()
        explored += 1
        if explored > limit_nodes:
            return None, explored
        if pos == goal:
            return path, explored
        if pos in visited:
            continue
        visited.add(pos)
        for nb in neighbors(pos, grid):
            if nb not in visited:
                stack.append((nb, path + [nb]))
    return None, explored

def manhattan(a,b):
    return abs(a[0]-b[0])+abs(a[1]-b[1])

def a_star_search(grid, start, goal):
    start_t = start
    goal_t = goal
    heap = []
    heapq.heappush(heap, (manhattan(start,goal), 0, start_t, [start_t]))
    cost_so_far = {start_t: 0}
    explored = 0
    while heap:
        f, g, pos, path = heapq.heappop(heap)
        explored += 1
        if pos == goal_t:
            return path, explored
        for nb in neighbors(pos, grid):
            new_g = g + 1
            if nb not in cost_so_far or new_g < cost_so_far[nb]:
                cost_so_far[nb] = new_g
                heapq.heappush(heap, (new_g + manhattan(nb, goal_t), new_g, nb, path + [nb]))
    return None, explored

# --------------------------
# Maze / Grid generator
# --------------------------
def generate_grid(rows, cols, obstacle_prob=0.18, trap_prob=0.02, seed=None):
    if seed is not None:
        random.seed(seed)
    grid = [["." for _ in range(cols)] for _ in range(rows)]
    # border walls not necessary, but we can add some obstacles
    for i in range(rows):
        for j in range(cols):
            if random.random() < obstacle_prob:
                grid[i][j] = "X"
            elif random.random() < trap_prob:
                grid[i][j] = "T"
    # ensure start and goal are free
    grid[0][0] = "S"
    grid[rows-1][cols-1] = "G"
    # clear a simple corridor to avoid impossible maze
    for i in range(rows):
        grid[i][0] = "." if grid[i][0] != "X" else "."
    for j in range(cols):
        grid[0][j] = "." if grid[0][j] != "X" else "."
    return grid

# --------------------------
# Game class
# --------------------------
class MazeRunnerGame:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Maze Runner — SWNOS (Basic Visuals)")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Arial", 18)
        self.large_font = pygame.font.SysFont("Arial", 22, bold=True)
        self.hud_font = pygame.font.SysFont("Verdana", 14)
        self.hud_title_font = pygame.font.SysFont("Verdana", 16, bold=True)

        # grid and positions
        self.grid = generate_grid(GRID_ROWS, GRID_COLS, obstacle_prob=0.18, trap_prob=0.02, seed=42)
        self.player = (0, 0)
        self.goal = (GRID_ROWS-1, GRID_COLS-1)
        # robot starts near bottom-left
        self.robot = (GRID_ROWS-1, 0)
        # pathinfo for drawing
        self.current_path = []
        self.current_nodes_explored = 0
        self.search_mode = MODE_ASTAR

        # learning agent memory
        self.learning_memory = defaultdict(lambda: defaultdict(int))
        self.prev_player_pos = None

        # robot internal state
        self.robot_mode = "CHASE"  # CHASE or PATROL
        self.last_search_time = time.time()
        self.search_cooldown = 0.6  # seconds between path recalculations

        # stats
        self.frame_count = 0

    def draw(self):
        self.screen.fill(WHITE)
        # draw grid
        for i in range(GRID_ROWS):
            for j in range(GRID_COLS):
                rect = pygame.Rect(j*CELL_SIZE, i*CELL_SIZE, CELL_SIZE, CELL_SIZE)
                cell = self.grid[i][j]
                if cell == "X":
                    pygame.draw.rect(self.screen, BLACK, rect)
                elif cell == "T":
                    pygame.draw.rect(self.screen, ORANGE, rect)
                elif cell == "S":
                    pygame.draw.rect(self.screen, GREY, rect)
                elif cell == "G":
                    pygame.draw.rect(self.screen, GREEN, rect)
                else:
                    pygame.draw.rect(self.screen, WHITE, rect)
                    pygame.draw.rect(self.screen, GREY, rect, 1)

        # draw current path highlight
        for (x,y) in self.current_path:
            if (x,y) != self.player and (x,y) != self.robot and (x,y) != self.goal:
                r = pygame.Rect(y*CELL_SIZE, x*CELL_SIZE, CELL_SIZE, CELL_SIZE)
                pygame.draw.rect(self.screen, YELLOW, r)

        # draw player, robot, goal
        pr = pygame.Rect(self.player[1]*CELL_SIZE+4, self.player[0]*CELL_SIZE+4, CELL_SIZE-8, CELL_SIZE-8)
        rr = pygame.Rect(self.robot[1]*CELL_SIZE+4, self.robot[0]*CELL_SIZE+4, CELL_SIZE-8, CELL_SIZE-8)
        pygame.draw.rect(self.screen, BLUE, pr)
        pygame.draw.rect(self.screen, RED, rr)

        # --- Modern HUD ---
        hud_y = GRID_ROWS * CELL_SIZE
        hud_height = HEIGHT - hud_y
        
        # Background Panel
        pygame.draw.rect(self.screen, (30, 33, 40), (0, hud_y, WIDTH, hud_height))
        # Top Accent Line
        pygame.draw.line(self.screen, (0, 150, 255), (0, hud_y), (WIDTH, hud_y), 3)

        # Columns configuration
        col1_x = 20
        col2_x = 220
        col3_x = 420
        
        # Row 1: Robot Status
        # Title
        title_surf = self.hud_title_font.render("ROBOT AI SYSTEM", True, (200, 200, 200))
        self.screen.blit(title_surf, (col1_x, hud_y + 15))
        
        # Mode
        mode_color = (100, 255, 100) if "A*" in self.search_mode else (255, 200, 80)
        mode_surf = self.hud_font.render(f"Algorithm: {self.search_mode}", True, mode_color)
        self.screen.blit(mode_surf, (col1_x, hud_y + 45))
        
        # State
        state_color = (255, 80, 80) if self.robot_mode == "CHASE" else (100, 200, 255)
        state_surf = self.hud_font.render(f"State: {self.robot_mode}", True, state_color)
        self.screen.blit(state_surf, (col1_x, hud_y + 65))

        # Row 1 (Col 2): Performance Metrics
        perf_title = self.hud_title_font.render("METRICS", True, (200, 200, 200))
        self.screen.blit(perf_title, (col2_x, hud_y + 15))

        path_len_str = str(len(self.current_path)) if self.current_path else "Calculating..."
        p_surf = self.hud_font.render(f"Path Length: {path_len_str}", True, (220, 220, 220))
        self.screen.blit(p_surf, (col2_x, hud_y + 45))

        n_surf = self.hud_font.render(f"Nodes Explored: {self.current_nodes_explored}", True, (220, 220, 220))
        self.screen.blit(n_surf, (col2_x, hud_y + 65))

        # Row 1 (Col 3): Learning & Env
        learn_title = self.hud_title_font.render("AWARENESS", True, (200, 200, 200))
        self.screen.blit(learn_title, (col3_x, hud_y + 15))

        mem_surf = self.hud_font.render(f"Memory Patterns: {len(self.learning_memory)}", True, (150, 150, 255))
        self.screen.blit(mem_surf, (col3_x, hud_y + 45))

        # Controls Footer (Bottom of HUD)
        ctrl_y = hud_y + 90
        controls_text = "ARROWS: Move  |  M: Switch Mode  |  R: Reset Map  |  C: Clear Memory"
        ctrl_surf = self.hud_font.render(controls_text, True, (120, 120, 130))
        # Center the controls text
        ctrl_rect = ctrl_surf.get_rect(center=(WIDTH // 2, ctrl_y))
        self.screen.blit(ctrl_surf, ctrl_rect)

        pygame.display.flip()

    def move_player(self, dx, dy):
        nx, ny = self.player[0] + dx, self.player[1] + dy
        if not in_bounds(nx, ny) or self.grid[nx][ny] == "X":
            return
        # record learning at intersection if applicable
        if self.prev_player_pos is not None:
            # if prev is intersection (more than 2 choices)
            choices = list(neighbors(self.prev_player_pos, self.grid))
            if len(choices) >= 3:
                # direction from prev to current
                dir_vec = (dx, dy)
                dir_name = DIRS.get(dir_vec)
                if dir_name:
                    self.learning_memory[self.prev_player_pos][dir_name] += 1
        self.prev_player_pos = (nx, ny)
        self.player = (nx, ny)

    def robot_reflex_avoid(self):
        # If trap adjacent to robot and reflex enabled, try step away
        if not REFLEX_AVOID_TRAP:
            return False
        rx, ry = self.robot
        for dx, dy in [(0,1),(1,0),(0,-1),(-1,0)]:
            ax, ay = rx+dx, ry+dy
            if in_bounds(ax, ay) and self.grid[ax][ay] == "T":
                # find a neighbor not a trap and not wall
                for ndx, ndy in [(0,1),(1,0),(0,-1),(-1,0)]:
                    sx, sy = rx+ndx, ry+ndy
                    if in_bounds(sx, sy) and self.grid[sx][sy] != "X" and self.grid[sx][sy] != "T":
                        self.robot = (sx, sy)
                        return True
        return False

    def robot_decide_and_move(self):
        # Decide robot action based on mode and learning
        # If robot is adjacent to trap -> reflex avoid
        if self.robot_reflex_avoid():
            self.current_path = []
            self.current_nodes_explored = 0
            return

        now = time.time()
        if now - self.last_search_time < self.search_cooldown:
            # follow current path if exists
            if len(self.current_path) >= 2:
                # step one along path
                self.robot = self.current_path[1]
                self.current_path = self.current_path[1:]
            return

        # choose target: either player's current pos or predicted pos (learning)
        target = self.player
        # if we have learning memory for player's last intersection, predict
        if self.prev_player_pos and self.prev_player_pos in self.learning_memory:
            # pick most likely direction
            counts = self.learning_memory[self.prev_player_pos]
            if counts:
                likely_dir = max(counts.items(), key=lambda kv: kv[1])[0]
                vec = INV_DIRS.get(likely_dir)
                if vec:
                    predicted = (self.prev_player_pos[0] + vec[0], self.prev_player_pos[1] + vec[1])
                    if in_bounds(predicted[0], predicted[1]) and self.grid[predicted[0]][predicted[1]] != "X":
                        # bias to intercept predicted spot
                        target = predicted

        # choose search algorithm according to mode
        path, explored = None, 0
        if self.search_mode == MODE_ASTAR:
            path, explored = a_star_search(self.grid, self.robot, target)
        elif self.search_mode == MODE_BFS:
            path, explored = bfs_search(self.grid, self.robot, target)
        else:
            path, explored = dfs_search(self.grid, self.robot, target)

        # if no path to player/target, maybe head to goal
        if not path:
            path, explored = a_star_search(self.grid, self.robot, self.goal)

        self.current_path = path or []
        self.current_nodes_explored = explored
        self.last_search_time = now

        # move one step along path
        if self.current_path and len(self.current_path) >= 2:
            self.robot = self.current_path[1]
            self.current_path = self.current_path[1:]

    def regenerate_map(self):
        self.grid = generate_grid(GRID_ROWS, GRID_COLS, obstacle_prob=0.18, trap_prob=0.03, seed=random.randint(0,9999))
        self.player = (0,0)
        self.goal = (GRID_ROWS-1, GRID_COLS-1)
        self.robot = (GRID_ROWS-1, 0)
        self.current_path = []
        self.current_nodes_explored = 0
        self.learning_memory.clear()
        self.prev_player_pos = None

    def handle_input(self):
        keys = pygame.key.get_pressed()
        moved = False
        if keys[pygame.K_LEFT]:
            self.move_player(0, -1); moved = True
        elif keys[pygame.K_RIGHT]:
            self.move_player(0, 1); moved = True
        elif keys[pygame.K_UP]:
            self.move_player(-1, 0); moved = True
        elif keys[pygame.K_DOWN]:
            self.move_player(1, 0); moved = True
        return moved

    def run(self):
        running = True
        while running:
            self.clock.tick(FPS)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_m:
                        # toggle search mode
                        if self.search_mode == MODE_ASTAR:
                            self.search_mode = MODE_BFS
                        elif self.search_mode == MODE_BFS:
                            self.search_mode = MODE_DFS
                        else:
                            self.search_mode = MODE_ASTAR
                    elif event.key == pygame.K_r:
                        self.regenerate_map()
                    elif event.key == pygame.K_c:
                        self.learning_memory.clear()
                        self.prev_player_pos = None

            moved = self.handle_input()
            # robot update
            self.robot_decide_and_move()

            # check win/lose
            if self.player == self.goal:
                print("You reached the goal! You win.")
                # regenerate map for new round
                self.regenerate_map()
            if self.robot == self.player:
                print("Robot caught you! Game resets.")
                self.regenerate_map()

            # draw
            self.draw()
            self.frame_count += 1

        pygame.quit()
        sys.exit()


# -------------
# helpers to adapt existing pathfinding functions for class access
def bfs_search(grid, start, goal):
    return bfs_search_impl(grid, start, goal)

def bfs_search_impl(grid, start, goal):
    q = deque([(start, [start])])
    visited = set([start])
    explored = 0
    while q:
        pos, path = q.popleft()
        explored += 1
        if pos == goal:
            return path, explored
        for nb in neighbors(pos, grid):
            if nb not in visited:
                visited.add(nb)
                q.append((nb, path + [nb]))
    return None, explored

def dfs_search(grid, start, goal):
    return dfs_search_impl(grid, start, goal)

def dfs_search_impl(grid, start, goal):
    stack = [(start, [start])]
    visited = set()
    explored = 0
    while stack:
        pos, path = stack.pop()
        explored += 1
        if pos == goal:
            return path, explored
        if pos in visited:
            continue
        visited.add(pos)
        for nb in neighbors(pos, grid):
            if nb not in visited:
                stack.append((nb, path + [nb]))
    return None, explored

def a_star_search(grid, start, goal):
    return a_star_search_impl(grid, start, goal)

def a_star_search_impl(grid, start, goal):
    heap = []
    heapq.heappush(heap, (manhattan(start, goal), 0, start, [start]))
    cost_so_far = {start:0}
    explored = 0
    while heap:
        f, g, pos, path = heapq.heappop(heap)
        explored += 1
        if pos == goal:
            return path, explored
        for nb in neighbors(pos, grid):
            new_g = g + 1
            if nb not in cost_so_far or new_g < cost_so_far[nb]:
                cost_so_far[nb] = new_g
                heapq.heappush(heap, (new_g + manhattan(nb, goal), new_g, nb, path + [nb]))
    return None, explored

# The above wrappers are provided so the class methods call the correct functions.
# However, redefine the functions to the implementations used by MazeRunnerGame
# (Bind the implementations)
bfs_search = bfs_search_impl
dfs_search = dfs_search_impl
a_star_search = a_star_search_impl

# --------------------------
# Run the game
# --------------------------
if __name__ == "__main__":
    game = MazeRunnerGame()
    game.run()
