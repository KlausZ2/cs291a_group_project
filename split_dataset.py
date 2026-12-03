"""Leave-one-out split of user sequences (SASRec-style).

Reads data/sequential/<domain>.txt produced by build_sequences.py and writes,
for each domain:

    train.txt : <user> <item_1> ... <item_{n-2}>   (history)
    valid.txt : <user> <item_{n-1}>                (second-to-last item)
    test.txt  : <user> <item_n>                    (last item)

Output: data/splits/<domain>/{train,valid,test}.txt
"""

import os

BASE_DIR = os.path.join(os.path.dirname(__file__), "data")
SEQ_DIR = os.path.join(BASE_DIR, "sequential")
OUT_DIR = os.path.join(BASE_DIR, "splits")

DOMAINS = ["Beauty", "Sports_and_Outdoors", "Toys_and_Games"]


def main():
    for domain in DOMAINS:
        seq_path = os.path.join(SEQ_DIR, f"{domain}.txt")
        out_dir = os.path.join(OUT_DIR, domain)
        os.makedirs(out_dir, exist_ok=True)

        n_users = 0
        with (
            open(seq_path, encoding="utf-8") as f,
            open(os.path.join(out_dir, "train.txt"), "w", encoding="utf-8") as f_train,
            open(os.path.join(out_dir, "valid.txt"), "w", encoding="utf-8") as f_valid,
            open(os.path.join(out_dir, "test.txt"), "w", encoding="utf-8") as f_test,
        ):
            for line in f:
                parts = line.split()
                user, items = parts[0], parts[1:]
                assert len(items) >= 3, f"sequence too short for {user}"
                f_train.write(user + " " + " ".join(items[:-2]) + "\n")
                f_valid.write(user + " " + items[-2] + "\n")
                f_test.write(user + " " + items[-1] + "\n")
                n_users += 1

        print(f"{domain}: {n_users} users -> {out_dir}")


if __name__ == "__main__":
    main()
