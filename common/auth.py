import hashlib, os, csv, datetime

USERS_CSV = "data/users.csv"

def _ensure_files():
    os.makedirs("data/players", exist_ok=True)
    if not os.path.exists(USERS_CSV):
        with open(USERS_CSV, "w", newline="") as f:
            csv.writer(f).writerow(["username", "salt", "password_hash", "created_at"])

def _hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000).hex()

def register(username, password):
    _ensure_files()
    username = username.strip().lower()
    if len(username) < 3: return False, "Username too short"
    
    with open(USERS_CSV) as f:
        for row in csv.DictReader(f):
            if row["username"] == username: return False, "User exists"
            
    salt = os.urandom(16)
    with open(USERS_CSV, "a", newline="") as f:
        csv.writer(f).writerow([username, salt.hex(), _hash(password, salt), datetime.datetime.now().isoformat()])
        
    with open(f"data/players/{username}.csv", "w", newline="") as f:
        csv.writer(f).writerow(["px", "py", "rx", "ry", "move_idx", "timestamp"])
    return True, "Registered successfully"

def login(username, password):
    _ensure_files()
    username = username.strip().lower()
    with open(USERS_CSV) as f:
        for row in csv.DictReader(f):
            if row["username"] == username:
                if _hash(password, bytes.fromhex(row["salt"])) == row["password_hash"]:
                    return True, username
                return False, "Wrong password"
    return False, "User not found"