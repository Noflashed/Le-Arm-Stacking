"""Live V8 monitoring. Workers keep running when the window closes."""
import json
import subprocess
import sys
import tkinter as tk
from tkinter import ttk
from robust import ROOT, CATEGORIES
from route import RUN, BASE

TRAIN=RUN/'training'
OUT=RUN/'evaluation'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def running(mode):
    import msvcrt
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/(mode+'.lock')).open('a+b') as f:
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            return True
        msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
    return False


def resume():
    for mode in ('baseline','select'):
        if running(mode):
            continue
        with (RUN/(mode+'.log')).open('a') as log:
            subprocess.Popen([sys.executable,'-u','reliability.py',mode,'--route'],cwd=ROOT,
                             stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)


def show(app):
    if hasattr(app,'dashboard') and app.dashboard.winfo_exists():
        app.dashboard.lift()
        return
    win=app.dashboard=tk.Toplevel(app.root)
    win.title('LeArm AI    /    V8 routing and reliability')
    win.configure(bg='#101721',padx=18,pady=14)
    def label(size=10):
        w=tk.Label(win,bg='#101721',fg='#edf4fb',font=('Segoe UI',size),anchor='w')
        w.pack(fill='x',pady=2)
        return w
    heading=label(14)
    validation=label()
    scores=label()
    fields=['Scenario','Tested','Passed','Stops','Failed','Collisions','Mean mm','Worst mm','Peak mN','Retries','Time s']
    table=ttk.Treeview(win,columns=fields,show='headings',height=10)
    for key in fields:
        table.heading(key,text=key)
        table.column(key,width=96 if key=='Scenario' else 81,anchor='center')
    table.pack(fill='x',pady=8)
    for key in ['Overall',*CATEGORIES]:
        table.insert('','end',iid=key)
    label().config(text='Alignment, average peak load and duration cover successful stacks. Stops count separately. All values are simulated.')
    bar=ttk.Frame(win)
    bar.pack(fill='x',pady=6)
    view=tk.StringVar(value='baseline')
    for item in ('baseline','selected'):
        ttk.Radiobutton(bar,text=item.title(),variable=view,value=item).pack(side='left',padx=5)
    ttk.Button(bar,text='Resume evaluations',command=resume).pack(side='left',padx=10)
    flag=TRAIN/'focus'
    focus=tk.BooleanVar(value=flag.exists())
    ttk.Checkbutton(bar,text='Prioritise training failures',variable=focus,
                    command=lambda:flag.touch() if focus.get() else flag.unlink(missing_ok=True)).pack(side='left')
    activity=label()
    history=label()
    choice=ttk.Combobox(win,state='readonly',width=95)
    choice.pack(fill='x',pady=6)
    entries={}
    detail=label()
    def details(*_):
        row=entries.get(choice.get())
        if row:
            s=row['spec']
            detail.config(text=f"{s['grams']:.1f} g   /   {s['edge_mm']:.1f} mm   /   Friction {s['friction']:.2f}   /   Lag {s['lag_ms']} ms   /   "
                          f"Dropout {s['dropout']:.0%}   /   Rejected {row['rejected']}   /   "+('Gap check' if s['blind'] else 'Virtual force'))
    choice.bind('<<ComboboxSelected>>',details)
    def play(path):
        if not app.busy and choice.get() in entries:
            win.withdraw()
            app.run_robust(entries[choice.get()],path)
    bar=ttk.Frame(win)
    bar.pack(fill='x',pady=5)
    for name,path in [('Replay recorded actions',None),('Retry V7 400k',BASE),('Retry latest',TRAIN/'latest.zip'),('Retry best',RUN/'best.zip')]:
        ttk.Button(bar,text=name,command=lambda p=path:play(p)).pack(side='left',padx=5)

    def refresh():
        try:
            heading.config(text=app.ppo_label['text'].split('Reward')[0])
            best=read(RUN/'best.json')
            vals=[]
            for step in range(0,500001,100000):
                v=read(OUT/f'validation_{step}.json')
                if v:
                    vals.append(('V7 400k' if not step else f'{step//1000}k')+f"  {v['passed']}/{v['count']}")
            leader=f"{best['step']:,} steps" if best.get('step') else 'baseline' if best else 'pending'
            validation.config(text='Validation passes    '+ '     '.join(vals)+'      |     Leader  '+leader)
            base=read(OUT/'baseline.json')
            same=(OUT/'same_as_baseline.json').exists()
            selected=base if same else read(OUT/'selected.json')
            scores.config(text=f"1,000 fixed cases     /     V7 400k {base.get('count',0)} tested     /     Selected "+
                          ('same as baseline' if same else f"{selected.get('count',0)} tested after selection"))
            report=base if view.get()=='baseline' else selected
            for cat in table.get_children():
                r=report if cat=='Overall' else report.get('categories',{}).get(cat,{})
                items=[r.get(k) for k in ('count','passed','stops','failed','collisions','mean_alignment','worst_alignment','mean_peak_mN','retries','seconds')]
                table.item(cat,values=[cat.title()]+['-' if x is None else round(x,2) for x in items])
            activity.config(text='   /   '.join(mode+(' running' if running(mode) else ' idle') for mode in ('baseline','select')))
            path=TRAIN/'history.jsonl'
            rows=[json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
            entries.clear()
            for row in reversed(rows):
                if 'failure' in row:
                    key=f"{row['failure'].split('_')[0]}    {row['category']}    {row['case']}    /    {row['outcome']}    /    seed {row['spec']['seed']}    /    {row['source']}"
                    entries[key]=row
            history.config(text=f"Training failures   {len(entries)} saved     /     {sum(x['source'] in ('replay','variant') for x in rows)} retries or variations trained")
            if tuple(entries)!=tuple(choice['values']):
                choice.config(values=list(entries))
                if entries and not choice.get():
                    choice.current(0)
                details()
        except (ValueError,OSError) as e:
            activity.config(text=str(e)[:100])
        win.after(1500,refresh)
    refresh()
