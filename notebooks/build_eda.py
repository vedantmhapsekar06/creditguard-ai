"""Rebuild and execute notebooks/eda.ipynb. Needs: pip install nbformat nbclient ipykernel"""

from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell as code
from nbformat.v4 import new_markdown_cell as md
from nbformat.v4 import new_notebook

HERE = Path(__file__).parent


def show(name: str) -> str:
    return f'Image(str(FIGURES / "eda_{name}.png"))'


CELLS = [
    md("# Exploring the credit card default data\n\n30,000 card clients in Taiwan, April to "
       "September 2005. The target is whether they defaulted in October. Everything after the "
       "data checks uses training clients only, so the hold-out stays unseen."),
    code("from IPython.display import Image\n\nfrom creditguard.config import FIGURES\n"
         "from creditguard.data import download, read_raw\n"
         "from creditguard.eda import run\n\ndownload()\nraw = read_raw()\nraw.head()"),
    md("## Is the data clean?\n\nThere are no missing values, but there are quieter problems."),
    code('without_id = raw.drop(columns="ID")\n{\n    "rows": len(raw),\n'
         '    "missing values": int(raw.isna().sum().sum()),\n'
         '    "exact copies of another client": int(without_id.duplicated().sum()),\n'
         '    "undocumented education codes": int(raw.EDUCATION.isin([0, 5, 6]).sum()),\n'
         '    "undocumented marriage codes": int((raw.MARRIAGE == 0).sum()),\n'
         '    "bill above the credit limit": int((raw.BILL_AMT1 > raw.LIMIT_BAL).sum()),\n}'),
    md("The repayment status has a gap: a one-month delay (code 1) is common in September "
       "(`PAY_0`) and almost absent in every earlier month. Trends across months should "
       "therefore count delays of two months or more."),
    code('raw[["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]].apply(\n'
         '    lambda s: s.value_counts()\n).fillna(0).astype(int)'),
    md("## How many clients default?\n\nA model that always says \"will pay\" would be 78% "
       "accurate, so accuracy is not a useful measure here."),
    code("tables = run()\n" + show("target_balance")),
    md("## Repayment status is the strongest signal\n\nThe rate doubles at one month late and "
       "jumps at two. It is not a smooth scale: clients who paid in full default *more* often "
       "than those who carried a balance."),
    code(show("repayment_status")),
    code('tables["status"].round(3)'),
    md("## Limits, use and payments\n\nHigher limits go with lower risk, probably because the bank "
       "gave them to safer clients. Paying only a sliver of the bill is a strong warning."),
    code(show("financial_drivers")),
    md("## Personal attributes\n\nDifferences are small next to repayment history. These columns "
       "are used only to audit fairness, never as model inputs."),
    code(show("demographics")),
    md("## Which features move with default?"),
    code(show("correlations")),
    md("Bills in neighbouring months are almost copies of each other. That is harmless for tree "
       "models, but SHAP importance is shared between them, so the dashboard also groups features "
       "by theme."),
    code('tables["bill_correlation"].round(2)'),
]

notebook = new_notebook(cells=CELLS)
notebook.metadata.kernelspec = {"name": "python3", "display_name": "Python 3", "language": "python"}
NotebookClient(notebook, timeout=120, resources={"metadata": {"path": str(HERE)}}).execute()
nbformat.write(notebook, HERE / "eda.ipynb")
