import pandas as pd

types = ["Running shoes", "Sandals", "Boots", "Sneakers", "Loafers",
         "Heels", "Slippers", "Hiking boots", "Football boots", "Flip-flops"]
colors = ["Black", "White", "Red", "Blue", "Green",
          "Brown", "Grey", "Pink", "Navy", "Beige"]

catalog = pd.DataFrame({"item_id": range(2000)})
catalog["category"] = [types[i % 10] for i in catalog["item_id"]]
catalog["name"] = [f"{colors[(i // 10) % 10]} {types[i % 10]} #{i}" for i in catalog["item_id"]]

catalog.to_parquet("catalog.parquet")
print(catalog.head(12))
