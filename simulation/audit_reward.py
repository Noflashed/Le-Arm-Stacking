import csv,json
import numpy as np
from outcome_env import OutcomeEnv
from robust_env import FAILURES, TRAIN
from robust import BASE
from ppo_play import load_agent

def audit():
    history=list(map(json.loads,(TRAIN/'history.jsonl').read_text().splitlines()))
    with (TRAIN/'episodes.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==len(history)
    for h,r in zip(history,rows):
        assert h['step']==int(r['step']) and h['outcome']==r['outcome']
        h['reward']=float(r['reward'])
    flipped=[h for h in history if 'failure' in h and h['reward']>0]
    print('Positive failures',len(flipped),'negative passes',sum(h['reward']<0 and h['outcome']=='pass' for h in history))
    model=load_agent(BASE)
    env=OutcomeEnv()
    try:
        # Exact actions exist for failures only. Use fresh baseline actions on normal scenes.
        examples=[next(h for h in flipped if h['outcome']==cause) for cause in ('alignment','lost support','height uncertain')]
        examples += [h for h in history if h['category']=='normal' and h['outcome']=='pass'][:2]
        for h in examples:
            replay='failure' in h
            actions=iter(np.load(FAILURES/(h['failure']+'.npy'))) if replay else None
            obs,_=env.reset(options={'spec':h['spec']})
            old=new=0
            while True:
                a=next(actions) if replay else model.predict(obs,deterministic=True)[0]
                obs,reward,done,_,info=env.step(a)
                old+=info['original_reward']
                new+=reward
                if done:
                    break
            print(h['step'],info['outcome'],round(old,3),round(new,3))
            if replay:
                assert info['outcome']==h['outcome'] and abs(h['reward']-old)<.001
            assert (new>0)==info['is_success']
    finally:
        env.close()

if __name__=='__main__':
    audit()
