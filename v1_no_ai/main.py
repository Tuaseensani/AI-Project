import pygame, sys, random, csv, datetime, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from common.auth import login, register

# --- Config & Colors ---
CELL_SIZE = 36
COLS, ROWS = 16, 12
W, H = COLS * CELL_SIZE, ROWS * CELL_SIZE + 80
WHITE, BLUE, GREEN, GREY, BLACK = (245,245,245), (50,120,230), (80,200,120), (160,160,160), (30,30,30)

class GameV1:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((W, H))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Arial", 20)
        
        self.state = "AUTH"
        self.username = ""
        self.password = ""
        self.active_field = "user"
        self.msg = ""
        
        self.reset_game()

    def reset_game(self):
        self.grid = [["." for _ in range(COLS)] for _ in range(ROWS)]
        for r in range(ROWS):
            for c in range(COLS):
                if random.random() < 0.18: self.grid[r][c] = "X"
        self.grid[0][0] = "."
        self.grid[ROWS-1][COLS-1] = "."
        
        self.player = (0, 0)
        self.goal = (ROWS-1, COLS-1)

    def log_move(self, dx, dy):
        # move_idx: 0=Right, 1=Down, 2=Left, 3=Up
        idx = 0 if dy == 1 else 1 if dx == 1 else 2 if dy == -1 else 3
        path = f"data/players/{self.username}.csv"
        with open(path, "a", newline="") as f:
            csv.writer(f).writerow([self.player[0], self.player[1], -1, -1, idx, datetime.datetime.now().isoformat()])

    def draw_auth(self):
        self.screen.fill((30, 33, 40))
        title = self.font.render("LOGIN / REGISTER", True, WHITE)
        self.screen.blit(title, (W//2 - title.get_width()//2, 50))
        
        # Draw User Box
        pygame.draw.rect(self.screen, GREY if self.active_field == "user" else WHITE, (W//2-100, 150, 200, 40), 2)
        u_txt = self.font.render(self.username + ("|" if self.active_field=="user" and pygame.time.get_ticks()%1000<500 else ""), True, WHITE)
        self.screen.blit(u_txt, (W//2-90, 160))
        
        # Draw Pass Box
        pygame.draw.rect(self.screen, GREY if self.active_field == "pass" else WHITE, (W//2-100, 210, 200, 40), 2)
        p_txt = self.font.render("*"*len(self.password) + ("|" if self.active_field=="pass" and pygame.time.get_ticks()%1000<500 else ""), True, WHITE)
        self.screen.blit(p_txt, (W//2-90, 220))
        
        # Instructions
        inst = self.font.render("TAB: Switch | ENTER: Login | R: Register", True, GREY)
        self.screen.blit(inst, (W//2 - inst.get_width()//2, 280))
        
        if self.msg:
            m = self.font.render(self.msg, True, (255, 100, 100))
            self.screen.blit(m, (W//2 - m.get_width()//2, 320))

    def draw_game(self):
        self.screen.fill(WHITE)
        for r in range(ROWS):
            for c in range(COLS):
                rect = pygame.Rect(c*CELL_SIZE, r*CELL_SIZE, CELL_SIZE, CELL_SIZE)
                if self.grid[r][c] == "X": pygame.draw.rect(self.screen, BLACK, rect)
                elif (r,c) == self.goal: pygame.draw.rect(self.screen, GREEN, rect)
                else: pygame.draw.rect(self.screen, GREY, rect, 1)
                
        pygame.draw.rect(self.screen, BLUE, (self.player[1]*CELL_SIZE+4, self.player[0]*CELL_SIZE+4, CELL_SIZE-8, CELL_SIZE-8))
        
        # HUD
        pygame.draw.rect(self.screen, (30,33,40), (0, ROWS*CELL_SIZE, W, 80))
        hud = self.font.render(f"User: {self.username} | ARROWS to move | R to reset map", True, WHITE)
        self.screen.blit(hud, (10, ROWS*CELL_SIZE + 30))

    def run(self):
        running = True
        while running:
            self.clock.tick(60)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    
                if self.state == "AUTH":
                    if event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_TAB:
                            self.active_field = "pass" if self.active_field == "user" else "user"
                        elif event.key == pygame.K_RETURN:
                            success, msg = login(self.username, self.password)
                            if success: self.state = "PLAY"; self.username = msg
                            else: self.msg = msg
                        elif event.key == pygame.K_r and pygame.key.get_mods() & pygame.KMOD_SHIFT:
                            success, msg = register(self.username, self.password)
                            self.msg = msg
                        elif event.key == pygame.K_BACKSPACE:
                            if self.active_field == "user": self.username = self.username[:-1]
                            else: self.password = self.password[:-1]
                        elif event.unicode.isprintable():
                            if self.active_field == "user": self.username += event.unicode
                            else: self.password += event.unicode
                            
                elif self.state == "PLAY":
                    if event.type == pygame.KEYDOWN:
                        dx, dy = 0, 0
                        if event.key == pygame.K_LEFT: dy = -1
                        elif event.key == pygame.K_RIGHT: dy = 1
                        elif event.key == pygame.K_UP: dx = -1
                        elif event.key == pygame.K_DOWN: dx = 1
                        elif event.key == pygame.K_r: self.reset_game()
                        
                        if dx or dy:
                            nx, ny = self.player[0]+dx, self.player[1]+dy
                            if 0 <= nx < ROWS and 0 <= ny < COLS and self.grid[nx][ny] != "X":
                                self.player = (nx, ny)
                                self.log_move(dx, dy)
                                if self.player == self.goal:
                                    print("You Win!")
                                    self.reset_game()

            if self.state == "AUTH": self.draw_auth()
            else: self.draw_game()
            pygame.display.flip()
        pygame.quit()

if __name__ == "__main__":
    print("Starting V1...")
    game = GameV1()
    print("Game initialized. Opening window...")
    game.run()
    print("Game closed.")