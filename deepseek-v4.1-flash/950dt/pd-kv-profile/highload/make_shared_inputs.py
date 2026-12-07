"""Build a 64-client, 32K-context wave with one common prefix and different tails."""
import json
from pathlib import Path
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parent
tokenizer=Tokenizer.from_file(str(ROOT.parent/'model'/'tokenizer.json'))
def encode(text):
    return tokenizer.encode(text,add_special_tokens=False).ids
def take(tokens, n):
    return (tokens * (1+n//len(tokens)))[:n]
common=take(encode(" The archive contains a record of each meeting and a copy of every letter."),32256)
colors=["green","blue","red","yellow","black","white","brown","pink"]
requests=[]
answers=[]
for lane in range(64):
    start=encode(f"\nRecord {lane} begins here.\n")
    answer=f"The {colors[lane%len(colors)]} notebook is on the wooden desk beside the open window. The first page lists the names of the passengers on the morning train."
    end=encode(f"\nCopy the entire input exactly.\nInput: The children are playing in the park.\nOutput: The children are playing in the park.\nInput: {answer}\nOutput:")
    filler=take(encode(" The clerk verified this entry in the archive."),32642-len(common)-len(start)-len(end))
    requests.append(dict(model="dsv41",prompt=common+start+filler+end,temperature=0,max_tokens=40,
                         return_token_ids=True,stop=["\n"]))
    answers.append(answer)
(ROOT/"shared-inputs.json").write_text(json.dumps(requests))
(ROOT/"shared-answers.json").write_text(json.dumps(answers))
