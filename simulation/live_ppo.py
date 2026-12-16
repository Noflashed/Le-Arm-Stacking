from studio import Studio,tk,dashboard,json

root=tk.Tk()
app=Studio(root)
root.title("LeArm AI   |   Live PPO metrics   |   Latest checkpoint replay")
root.lift()
root.attributes("-topmost",True)
root.after(1000,lambda:root.attributes("-topmost",False))
app.speed.set(1)


def preview():
    path=dashboard.TRAIN/'history.jsonl'
    model=dashboard.TRAIN/'latest.zip'
    if model.exists() and path.exists():
        for line in reversed(path.read_text().splitlines()):
            try:
                row=json.loads(line)
            except ValueError:
                continue
            if row['decisions']>1:
                app.run_robust(row,model)
                return
    dashboard.show(app)


root.after(1100,preview)
root.mainloop()
