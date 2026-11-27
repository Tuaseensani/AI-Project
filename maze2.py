"""
AI Maze Runner — Hybrid Intelligent System (Final Smooth)
Features:
- Search: BFS, DFS, A*, Minimax (Alpha-Beta Pruning).
- Fuzzy Logic: Explicit Rules (IF-THEN) for state estimation.
- ML: ANN & KNN for player prediction (Ambush strategies).
- Reflex: Hazard avoidance (Traps) with stun mechanics.
- Summary Screen: Post-round statistics (2s).
- Controls/Speed: Smooth 60FPS + time-based throttling. AI is 25% slower.
- Interface: Modern Dark HUD.
"""

import pygame
import sys
import random
import math
import time
import heapq
import csv
import os
from collections import deque, defaultdict

# Try importing ML libraries
try:
    import numpy as np
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.cluster import KMeans
    from sklearn.neural_network import MLPClassifier
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    print("Warning: scikit-learn/numpy not found. ML features disabled.")

# --------- Config ----------
CELL_SIZE = 36
GRID_COLS = 16
GRID_ROWS = 12
WIDTH = CELL_SIZE * GRID_COLS
HEIGHT = CELL_SIZE * GRID_ROWS + 120
FPS = 60 # Smoother framerate

# Colors
# Colors - Modern Dark/Neon Theme
BACKGROUND = (15, 18, 25)
GRID_LINE = (30, 35, 45)
WALL = (45, 55, 70)
PLAYER = (0, 220, 255)      # Neon Cyan
ROBOT = (255, 60, 90)       # Neon Red/Pink
GOAL = (50, 255, 120)       # Neon Green
TRAP = (255, 100, 50)       # Neon Orange
PATH = (255, 220, 50)       # Gold
CLUSTER = (180, 80, 255)    # Purple
TEXT_COLOR = (220, 230, 240)
HUD_BG = (25, 30, 40)
WHITE = (255, 255, 255)

# --------------------------
# AI & Logic Utilities (Unchanged)
# --------------------------

class FuzzySet:
    def __init__(self, name, x0, x1, x2):
        self.name = name
        self.x0, self.x1, self.x2 = x0, x1, x2
    
    def membership(self, v):
        if v <= self.x0 or v >= self.x2: return 0.0
        if v == self.x1: return 1.0
        if v < self.x1: return (v - self.x0) / (self.x1 - self.x0)
        return (self.x2 - v) / (self.x2 - self.x1)

class FuzzyExpertSystem:
    def __init__(self):
        self.dist_close = FuzzySet("CLOSE", 0, 2, 6)
        self.dist_medium = FuzzySet("MEDIUM", 4, 8, 12)
        self.dist_far = FuzzySet("FAR", 10, 15, 99)
        self.aggr_low = FuzzySet("LOW", 0, 20, 40)
        self.aggr_med = FuzzySet("MED", 30, 50, 70)
        self.aggr_high = FuzzySet("HIGH", 60, 80, 100)
        
    def evaluate(self, distance, visible):
        mu_close = self.dist_close.membership(distance)
        mu_med = self.dist_medium.membership(distance)
        mu_far = self.dist_far.membership(distance)
        vis_score = 1.0 if visible else 0.2
        rule1 = min(mu_close, vis_score)
        rule2 = min(mu_close, 1.0-vis_score)
        rule3 = min(mu_med, vis_score)
        rule4 = mu_far
        numerator = (rule1 * 90) + (rule2 * 50) + (rule3 * 85) + (rule4 * 20)
        denominator = rule1 + rule2 + rule3 + rule4 + 0.01
        score = numerator / denominator
        return score

class MLBrain:
    def __init__(self, filename="player_data.csv"):
        self.filename = filename
        self.history_X = []
        self.history_y = []
        self.player_history = []
        self.cluster_centers = []
        if HAS_SKLEARN:
            self.clf = KNeighborsClassifier(n_neighbors=5)
            self.mlp = MLPClassifier(hidden_layer_sizes=(16,16), max_iter=200, warm_start=True)
            self.kmeans = KMeans(n_clusters=3, n_init=10)
            self.fitted = False
            self.load_and_train()

    def load_and_train(self):
        if not os.path.exists(self.filename): return
        try:
            with open(self.filename, mode='r') as f:
                reader = csv.reader(f)
                header = next(reader, None)
                for row in reader:
                    if len(row) < 5: continue
                    px, py, rx, ry = int(row[0]), int(row[1]), int(row[2]), int(row[3])
                    mv = int(row[4])
                    feat = [px-rx, py-ry, px, py]
                    self.history_X.append(feat)
                    self.history_y.append(mv)
                    self.player_history.append([px, py])
            if len(self.history_X) > 5:
                # This is where the model trains in "Real Time" (or rather, at startup/reload)
                print(f"Retraining ML models with {len(self.history_X)} samples...")
                X = np.array(self.history_X)
                y = np.array(self.history_y)
                self.clf.fit(X, y)
                self.mlp.fit(X, y)
                if len(self.player_history) > 10:
                    self.kmeans.fit(self.player_history)
                    self.cluster_centers = self.kmeans.cluster_centers_
                self.fitted = True
                print("Training Complete.")
        except Exception as e:
            print(f"ML Load Error: {e}")

    def log(self, p_pos, r_pos, p_move_idx):
        if not HAS_SKLEARN: return
        feat = [p_pos[0]-r_pos[0], p_pos[1]-r_pos[1], p_pos[0], p_pos[1]]
        self.history_X.append(feat)
        self.history_y.append(p_move_idx)
        self.player_history.append(list(p_pos))
        
    def save_data(self):
        try:
            with open(self.filename, mode='w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["px", "py", "rx", "ry", "move_idx"])
                for i in range(len(self.history_X)):
                    feat = self.history_X[i]
                    target = self.history_y[i]
                    px, py = feat[2], feat[3]
                    rx, ry = px - feat[0], py - feat[1]
                    writer.writerow([px, py, rx, ry, target])
            print("Patterns Saved.")
        except Exception as e:
             print(f"Save Error: {e}")

    def predict_move(self, p_pos, r_pos):
        if not self.fitted: return None
        feat = [p_pos[0]-r_pos[0], p_pos[1]-r_pos[1], p_pos[0], p_pos[1]]
        try:
            return self.clf.predict([feat])[0]
        except: return None

# --------------------------
# Main Game Class
# --------------------------

class MazeRunnerGame:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("AI Maze Runner — Smooth 60FPS + 75% AI Speed")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        
        # Fonts
        self.hud_font = pygame.font.SysFont("Verdana", 14)
        self.hud_title_font = pygame.font.SysFont("Verdana", 16, bold=True)
        self.large_font = pygame.font.SysFont("Verdana", 24, bold=True)

        self.fuzzy = FuzzyExpertSystem()
        self.ml = MLBrain()

        self.robot_state = "Auto" 
        
        # Speed Control
        self.last_search_time = time.time()
        self.search_cooldown = 0.6 
        
        # Smooth Movement Timers (ms)
        self.player_move_delay = 90  
        self.last_player_move = 0
        
        # Robot Speed (75% of Player)
        # Using accumulator at 60FPS: we want ~8.25 moves/sec. 60FPS -> 0.1375 moves/frame
        self.ai_move_accumulator = 0.0
        self.ai_speed_inc = 0.1375

        # Stats
        self.rounds_played = 0
        self.game_state = "PLAYING"
        self.summary_timer = 0
        self.last_round_info = {}
        
        # Stun Logic
        self.player_stun = 0
        self.robot_stun = 0
        
        self.construct_level()

    def construct_level(self):
        self.grid = self.generate_grid()
        self.player = (0, 0)
        self.goal = (GRID_ROWS-1, GRID_COLS-1)
        self.robot = (GRID_ROWS-1, 0)
        self.path = []
        self.nodes_explored = 0
        self.aggression = 0
        self.ai_algo_name = "Wait"
        self.last_search_time = time.time()
        self.player_stun = 0
        self.robot_stun = 0
        self.last_player_move = 0
        self.ai_move_accumulator = 0.0

    def generate_grid(self):
        rows, cols = GRID_ROWS, GRID_COLS
        grid = [["." for _ in range(cols)] for _ in range(rows)]
        for r in range(rows):
            for c in range(cols):
                dice = random.random()
                if dice < 0.18: grid[r][c] = "X"
                elif dice < 0.23: grid[r][c] = "T"
        for r,c in [(0,0), (rows-1, cols-1), (rows-1, 0)]:
            grid[r][c] = "."
            for dr, dc in [(0,1),(1,0),(-1,0),(0,-1)]:
                nr, nc = r+dr, c+dc
                if 0 <= nr < rows and 0 <= nc < cols: grid[nr][nc] = "."
        return grid

    def get_neighbors(self, pos):
        r, c = pos
        moves = []
        for dr, dc in [(0,1), (1,0), (0,-1), (-1,0)]:
            nr, nc = r+dr, c+dc
            if 0 <= nr < GRID_ROWS and 0 <= nc < GRID_COLS:
                cell = self.grid[nr][nc]
                if cell == "X": continue
                moves.append((nr, nc))
        return moves

    # --- AI Logic ---
    def minimax_decision(self, depth=3):
        best_val = -float('inf')
        best_move = self.robot
        moves = self.get_neighbors(self.robot)
        if not moves: return self.robot, 0
        alpha = -float('inf')
        beta = float('inf')
        count = 0
        for move in moves:
            val = self.min_value(move, self.player, depth-1, alpha, beta)
            count += 1
            if val > best_val:
                best_val = val
                best_move = move
            alpha = max(alpha, best_val)
        return best_move, count

    def max_value(self, r_pos, p_pos, depth, alpha, beta):
        if depth == 0 or r_pos == p_pos: return -(abs(r_pos[0]-p_pos[0]) + abs(r_pos[1]-p_pos[1]))
        v = -float('inf')
        for move in self.get_neighbors(r_pos):
            v = max(v, self.min_value(move, p_pos, depth-1, alpha, beta))
            if v >= beta: return v
            alpha = max(alpha, v)
        return v

    def min_value(self, r_pos, p_pos, depth, alpha, beta):
        if depth == 0 or r_pos == p_pos: return -(abs(r_pos[0]-p_pos[0]) + abs(r_pos[1]-p_pos[1]))
        v = float('inf')
        for move in self.get_neighbors(p_pos):
             v = min(v, self.max_value(r_pos, move, depth-1, alpha, beta))
             if v <= alpha: return v
             beta = min(beta, v)
        return v

    def bfs(self, start, end):
        q = deque([(start, [start])])
        visited = {start}
        while q:
            curr, path = q.popleft()
            if curr == end: return path, len(visited)
            for nb in self.get_neighbors(curr):
                if nb not in visited:
                    visited.add(nb); q.append((nb, path + [nb]))
        return [], len(visited)

    def dfs(self, start, end):
        stack = [(start, [start])]
        visited = {start}
        while stack:
            curr, path = stack.pop()
            if curr == end: return path, len(visited)
            nbs = self.get_neighbors(curr)
            random.shuffle(nbs) # Randomized DFS
            for nb in nbs:
                if nb not in visited:
                    visited.add(nb); stack.append((nb, path + [nb]))
        return [], len(visited)

    def a_star(self, start, end):
        pq = []
        heapq.heappush(pq, (0, 0, start, [start]))
        visited = {start: 0}
        nodes = 0
        while pq:
            f, g, curr, path = heapq.heappop(pq)
            nodes += 1
            if curr == end: return path, nodes
            for nb in self.get_neighbors(curr):
                new_g = g + 1
                cost = 15 if self.grid[nb[0]][nb[1]] == "T" else 1 # High cost for traps
                new_g += cost
                if nb not in visited or new_g < visited[nb]:
                    visited[nb] = new_g
                    h = abs(nb[0]-end[0]) + abs(nb[1]-end[1])
                    heapq.heappush(pq, (new_g + h, new_g, nb, path + [nb]))
        return [], nodes

    # --- Update Loop ---
    def robot_think_and_move(self):
        # Stun Check
        if self.robot_stun > 0:
            self.robot_stun -= 1
            return
            
        # Speed Check (Accumulator)
        self.ai_move_accumulator += self.ai_speed_inc
        if self.ai_move_accumulator < 1.0:
            return
        self.ai_move_accumulator -= 1.0

        # Classic Speed Logic with Cooldown
        now = time.time()
        if now - self.last_search_time < self.search_cooldown:
            # Move along path
            if len(self.path) >= 2:
                # Trap Check on Step
                next_step = self.path[1]
                if self.grid[next_step[0]][next_step[1]] == "T":
                     pass 
                
                self.robot = next_step
                self.path = self.path[1:]
            return

        # Time to re-think
        dist = math.hypot(self.player[0]-self.robot[0], self.player[1]-self.robot[1])
        visible = True 
        
        # Decide Strategy
        strategy = self.robot_state
        target = self.player
        
        if self.robot_state == "Auto":
            self.aggression = self.fuzzy.evaluate(dist, visible)
            if self.aggression > 75: strategy = "Minimax"
            elif self.aggression > 55: strategy = "Ambush"
            elif self.aggression > 30: strategy = "A*"
            else: strategy = "BFS"
        
        self.ai_algo_name = f"{strategy}"

        path = []
        count = 0
        
        if strategy == "Minimax":
            next_pos, count = self.minimax_decision(depth=2)
            if next_pos != self.robot: path = [self.robot, next_pos]
        elif strategy == "Ambush":
            pred_idx = self.ml.predict_move(self.player, self.robot)
            if pred_idx is not None:
                deltas = [(0,1), (1,0), (0,-1), (-1,0)]
                dr, dc = deltas[pred_idx]
                target = (self.player[0]+dr*2, self.player[1]+dc*2)
                target = (max(0, min(GRID_ROWS-1, target[0])), max(0, min(GRID_COLS-1, target[1])))
            path, count = self.a_star(self.robot, target)
        elif strategy == "BFS":
             path, count = self.bfs(self.robot, self.player)
        elif strategy == "DFS":
             path, count = self.dfs(self.robot, self.player)
        else:
             path, count = self.a_star(self.robot, self.player)

        self.nodes_explored = count
        self.path = path or []
        self.last_search_time = now # Reset timer
        
        # Take first step immediately after thinking
        if self.path and len(self.path) > 1:
            next_step = self.path[1]
            if self.grid[next_step[0]][next_step[1]] == "T": self.robot_stun = 60 # 1 sec stun at 60fps
            self.robot = next_step
            self.path = self.path[1:]

    def handle_round_end(self, result):
        self.last_round_info = {
            "result": result, 
            "rounds": self.rounds_played+1, 
            "aggression": int(self.aggression), 
            "nodes": self.nodes_explored,
            "patterns": len(self.ml.history_X)
        }
        self.ml.save_data()
        self.game_state = "SUMMARY"
        self.summary_timer = pygame.time.get_ticks()

    def draw_summary(self):
        # Semi-transparent overlay
        overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        overlay.fill((10, 12, 18, 230))
        self.screen.blit(overlay, (0,0))
        
        res = self.last_round_info.get("result", "")
        color = GOAL if res == "GOAL" else ROBOT
        
        # Center Box
        cx, cy = WIDTH//2, HEIGHT//2
        pygame.draw.rect(self.screen, HUD_BG, (cx-150, cy-120, 300, 240), border_radius=12)
        pygame.draw.rect(self.screen, color, (cx-150, cy-120, 300, 240), 2, border_radius=12)

        lines = [
            ("ROUND COMPLETE", TEXT_COLOR),
            (f"{res}", color), 
            (f"Nodes Explored: {self.last_round_info.get('nodes')}", TEXT_COLOR),
            (f"AI Aggression: {self.last_round_info.get('aggression')}%", TEXT_COLOR),
            (f"ML Patterns: {self.last_round_info.get('patterns')}", CLUSTER),
        ]
        
        y_off = cy - 80
        for i, (txt, col) in enumerate(lines):
            font = self.large_font if i == 1 else self.hud_title_font if i == 0 else self.hud_font
            surf = font.render(txt, True, col)
            rect = surf.get_rect(center=(cx, y_off))
            self.screen.blit(surf, rect)
            y_off += 35 if i < 2 else 25

        # Progress bar decoration
        pygame.draw.rect(self.screen, (50, 50, 50), (cx-100, cy+80, 200, 6), border_radius=3)
        prog = min(1.0, (pygame.time.get_ticks() - self.summary_timer) / 2000.0)
        pygame.draw.rect(self.screen, color, (cx-100, cy+80, int(200*prog), 6), border_radius=3)
        
        pygame.display.flip()

    def draw_hud(self):
        hud_y = GRID_ROWS * CELL_SIZE
        hud_height = HEIGHT - hud_y
        
        # Background & Separator
        pygame.draw.rect(self.screen, HUD_BG, (0, hud_y, WIDTH, hud_height))
        pygame.draw.line(self.screen, (0, 100, 200), (0, hud_y), (WIDTH, hud_y), 2)
        
        # Sections
        # We'll use panels for a tech look
        def draw_panel(x, label, items, color_accent):
            # pygame.draw.rect(self.screen, (35, 40, 50), (x, hud_y+10, 190, 80), border_radius=8)
            self.screen.blit(self.hud_title_font.render(label, True, color_accent), (x+10, hud_y + 15))
            for i, (txt, col) in enumerate(items):
                self.screen.blit(self.hud_font.render(txt, True, col), (x+15, hud_y + 40 + i*20))

        # AI Status
        algo_c = GOAL if "A*" in self.ai_algo_name else PATH
        state_c = ROBOT if "CHASE" in self.robot_state or "Minimax" in self.robot_state else PLAYER
        draw_panel(10, "SYSTEM STATUS", [
            (f"Algorithm: {self.ai_algo_name}", algo_c),
            (f"State: {self.robot_state}", state_c)
        ], (200, 200, 200))

        # Metrics
        draw_panel(210, "TELEMETRY", [
            (f"Path Len: {len(self.path)}", TEXT_COLOR),
            (f"Explored: {self.nodes_explored}", TEXT_COLOR)
        ], (200, 200, 200))

        # Awareness
        draw_panel(410, "NEURAL MEMORY", [
            (f"Samples: {len(self.ml.history_X)}", CLUSTER)
        ], (200, 200, 200))

        # Footer
        footer = "ARROWS: Move | 0:Auto | 1:BFS | 2:A* | 3:Mini | 4:DFS | R:Reset"
        c_surf = self.hud_font.render(footer, True, (100, 110, 120))
        self.screen.blit(c_surf, c_surf.get_rect(center=(WIDTH // 2, hud_y + 90)))

    def run(self):
        running = True
        while running:
            self.clock.tick(FPS)
            current_time = pygame.time.get_ticks()

            if self.game_state == "SUMMARY":
                self.draw_summary()
                if current_time - self.summary_timer > 2000: # 2 Seconds
                    self.rounds_played += 1
                    self.construct_level()
                    self.game_state = "PLAYING"
                for e in pygame.event.get(): 
                    if e.type == pygame.QUIT: running = False
                continue

            # Input Handling
            for event in pygame.event.get():
                if event.type == pygame.QUIT: running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_r: self.construct_level()
                    elif event.key == pygame.K_0: self.robot_state = "Auto"
                    elif event.key == pygame.K_1: self.robot_state = "BFS"
                    elif event.key == pygame.K_2: self.robot_state = "A*"
                    elif event.key == pygame.K_3: self.robot_state = "Minimax"
                    elif event.key == pygame.K_4: self.robot_state = "DFS"
            
            # Continuous smooth movement check
            # Player can move every 90ms
            if self.player_stun > 0:
                self.player_stun -= 1
            elif current_time - self.last_player_move > self.player_move_delay:
                keys = pygame.key.get_pressed()
                dx, dy, midx = 0, 0, -1
                if keys[pygame.K_LEFT]:  dx, dy = 0, -1; midx = 2
                elif keys[pygame.K_RIGHT]: dx, dy = 0, 1; midx = 0
                elif keys[pygame.K_UP]:    dx, dy = -1, 0; midx = 3
                elif keys[pygame.K_DOWN]:  dx, dy = 1, 0; midx = 1
                
                if dx or dy:
                    nx, ny = self.player[0]+dx, self.player[1]+dy
                    if 0 <= nx < GRID_ROWS and 0 <= ny < GRID_COLS and self.grid[nx][ny] != "X":
                        self.player = (nx, ny)
                        self.last_player_move = current_time
                        self.ml.log(self.player, self.robot, midx)
                        
                        if self.player == self.goal: self.handle_round_end("GOAL")
                        elif self.player == self.robot: self.handle_round_end("CAUGHT")
                        
                        if self.grid[nx][ny] == "T":
                            self.player_stun = 30 

            # Update Robot
            self.robot_think_and_move()
            if self.player == self.robot: self.handle_round_end("CAUGHT")

            # Draw
            # Draw Base
            self.screen.fill(BACKGROUND)
            
            # Draw Grid Lines
            for c in range(GRID_COLS + 1):
                pygame.draw.line(self.screen, GRID_LINE, (c * CELL_SIZE, 0), (c * CELL_SIZE, GRID_ROWS * CELL_SIZE))
            for r in range(GRID_ROWS + 1):
                pygame.draw.line(self.screen, GRID_LINE, (0, r * CELL_SIZE), (WIDTH, r * CELL_SIZE))

            # Draw Map Elements
            for r in range(GRID_ROWS):
                for c in range(GRID_COLS):
                    x, y = c * CELL_SIZE, r * CELL_SIZE
                    cell_type = self.grid[r][c]
                    center = (x + CELL_SIZE // 2, y + CELL_SIZE // 2)
                    
                    if cell_type == "X": # Wall
                        pygame.draw.rect(self.screen, WALL, (x+2, y+2, CELL_SIZE-4, CELL_SIZE-4), border_radius=4)
                    elif cell_type == "T": # Trap
                        pygame.draw.rect(self.screen, (40, 20, 20), (x+1, y+1, CELL_SIZE-2, CELL_SIZE-2)) # Darker backing
                        # Cross shape for trap
                        pygame.draw.line(self.screen, TRAP, (x+10, y+10), (x+CELL_SIZE-10, y+CELL_SIZE-10), 3)
                        pygame.draw.line(self.screen, TRAP, (x+10, y+CELL_SIZE-10), (x+CELL_SIZE-10, y+10), 3)
                    elif (r,c) == self.goal: # Goal
                        # Concentric circles
                        pygame.draw.circle(self.screen, GOAL, center, 12)
                        pygame.draw.circle(self.screen, WHITE, center, 8)
                        pygame.draw.circle(self.screen, GOAL, center, 4)

            # Draw Path
            if len(self.path) > 1:
                pts = [(c*CELL_SIZE + CELL_SIZE//2, r*CELL_SIZE + CELL_SIZE//2) for (r,c) in self.path]
                if len(pts) >= 2:
                    pygame.draw.lines(self.screen, PATH, False, pts, 3)
                for (r,c) in self.path:
                    pygame.draw.circle(self.screen, PATH, (c*CELL_SIZE + CELL_SIZE//2, r*CELL_SIZE + CELL_SIZE//2), 3)

            # Draw Agents
            pr, pc = self.player
            rr, rc = self.robot
            
            # Player (Circle + Glow attempt using outline)
            p_center = (pc * CELL_SIZE + CELL_SIZE // 2, pr * CELL_SIZE + CELL_SIZE // 2)
            pygame.draw.circle(self.screen, PLAYER, p_center, 10)
            pygame.draw.circle(self.screen, (100, 255, 255), p_center, 14, 1) # Halo
            
            # Robot (Circle + Glow attempt)
            r_center = (rc * CELL_SIZE + CELL_SIZE // 2, rr * CELL_SIZE + CELL_SIZE // 2)
            pygame.draw.circle(self.screen, ROBOT, r_center, 10)
            pygame.draw.circle(self.screen, (255, 150, 150), r_center, 14, 1) # Halo
            
            # Draw Stun Indicators
            if self.player_stun > 0:
                pygame.draw.circle(self.screen, TRAP, p_center, 16, 2)
            if self.robot_stun > 0:
                pygame.draw.circle(self.screen, TRAP, r_center, 16, 2)

            # Draw Clusters
            if HAS_SKLEARN and hasattr(self.ml, 'cluster_centers'):
                 for (cx, cy) in self.ml.cluster_centers:
                     px = int(cy * CELL_SIZE + CELL_SIZE/2)
                     py = int(cx * CELL_SIZE + CELL_SIZE/2)
                     pygame.draw.circle(self.screen, CLUSTER, (px, py), 5)
                     pygame.draw.circle(self.screen, CLUSTER, (px, py), 12, 1)

            self.draw_hud()
            pygame.display.flip()
        
        self.ml.save_data()
        pygame.quit()
        sys.exit()

if __name__ == "__main__":
    MazeRunnerGame().run()
