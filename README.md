# AI Maze Runner — Hybrid Intelligent System

A sophisticated Python Pygame project demonstrating advanced AI agents, Fuzzy Logic, and Machine Learning in a grid-based chase game.

![Game Preview](https://via.placeholder.com/800x400?text=AI+Maze+Runner+Preview) 
*(Note: Replace with actual screenshot if available)*

## 🎮 How to Play

You are the **Blue** square. Your goal is to reach the **Green** square without being caught by the **Red** robot.

### 🎨 Visual Legend / Blocks
- **Blue Square**: Player (You).
- **Red Square**: AI Hunter Robot.
- **Green Square**: The Goal.
- **Black Blocks**: Walls (Obstacles).
- **Orange Blocks**: **TRAPS!** ⚠️
    - Stepping on these will **stun** you for short duration.
    - The AI also avoids them but gets stunned longer if forced to step on one.
- **Purple Dots**: Predicted "Hotspots". These are ML Cluster centers showing where the AI thinks you frequent the most based on past games.
- **Yellow Path**: The AI's current calculated path.

### ⌨️ Controls
- **Arrow Keys**: Move Up/Down/Left/Right (Hold for smooth movement).
- **R**: Regenerate/Reset the Map.
- **0 - 4**: Switch AI Mode manually.
    - `0`: **Auto (Hybrid)** - The AI decides the best strategy using Fuzzy Logic.
    - `1`: **BFS** - Breadth-First Search (Shortest path, dumb).
    - `2`: **A*** - A-Star Search (Optimal path, smart).
    - `3`: **Minimax** - Adversarial Agent (Tries to corner you).
    - `4`: **DFS** - Depth-First Search (Random looking, inefficient).

---

## 🧠 AI & Intelligent Systems

This project implements a "Hybrid Intelligence" architecture combining multiple fields of AI:

### 1. Search Algorithms
*   **BFS (Breadth-First Search)**: Guarantees shortest path but calculates blindly. Used when the AI is confused or Aggression is low.
*   **DFS (Depth-First Search)**: Explores deep variants. Used for "Patrol" or erratic behavior.
*   **A* (A-Star)**: Uses Manhattan Heuristic to find the fastest path efficiently. Used for direct chasing.
*   **Minimax (Alpha-Beta Pruning)**: A classic game-theory algorithm. Instead of just chasing, it looks 2 steps ahead to see where *you* might move to maximize your distance, and tries to minimize that. It cuts off corners and traps you.

### 2. Fuzzy Logic Expert System (`FuzzyExpertSystem`)
Instead of hard-coded `if distance < 5`, we use Fuzzy Logic to mimic human intuition.
*   **Inputs**: Distance (Close, Medium, Far) and Visibility.
*   **Rules**:
    *   *IF Player is Close AND Visible THEN Aggression is HIGH.*
    *   *IF Player is Far THEN Aggression is LOW.*
*   **Output**: An "Aggression Score" (0-100) which dictates which algorithm runs (e.g., High Aggression = Minimax/Ambush).

### 3. Machine Learning Brain (`MLBrain`)
The AI learns from you every time you move!
*   **Data Collection**: Saves every move you make relative to the robot into `player_data.csv`.
*   **KNN (K-Nearest Neighbors)**: Recognizes your movement patterns (e.g., "When player is to my top-right, they usually go Up"). Used for prediction.
*   **K-Means Clustering**: Identifies "Hotspots" on the map where you tend to stay (drawn as Purple circles).
*   **Ambush Strategy**: Uses ML predictions to target 2 tiles *ahead* of you, cutting you off instead of chasing your tail.

### 4. Reflex Agent
A low-level system that overrides high-level planning for immediate survival.
*   **Trap Avoidance**: If the Robot is about to step on an Orange Trap, the Reflex system might halt movement or force a repath unless the goal is imminent.

---

## 📂 Code Structure (`maze2.py`)

Here represents the main functions and classes in the codebase:

### **Core Classes**
*   **`MazeRunnerGame`**: The main engine. Handles the game loop (60 FPS), drawing `draw()`, input `handle_input()`, and state management.
*   **`FuzzyExpertSystem`**: Contains the fuzzy sets and `evaluate(distance, visible)` function to return an Aggression score.
*   **`MLBrain`**: Handles loading/saving `player_data.csv`, training Scikit-Learn models, and running `predict_move()`.

### **Key Functions**
*   **`robot_think_and_move()`**: The "Brain" of the cycle.
    1.  Checks Stun/Speed timers.
    2.  Calls Fuzzy System to get Aggression.
    3.  Selects Strategy (Auto/BFS/A*/Minimax).
    4.  Executes Search.
    5.  Moves Robot.
*   **`minimax_decision(depth)`**: The implementation of the Adversarial agent using Alpha-Beta pruning recursion.
*   **`a_star(start, end)`**: Standard A* implementation with penalties for Traps.
*   **`handle_round_end(result)`**: Saves data, triggers the Summary screen, and increases difficulty (Round counter).

---

## 🛠 Dependencies
*   **Python 3.10+**
*   **Pygame**: For rendering and game loop.
*   **Scikit-Learn**: For K-Nearest Neighbors and K-Means clustering.
*   **NumPy**: Required by Scikit-Learn.

## 🚀 Setup & Run
1.  Install dependencies:
    ```bash
    pip install pygame scikit-learn numpy
    ```
2.  Run the game:
    ```bash
    python maze2.py
    ```
