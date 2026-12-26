import os as _os
BASE = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys; sys.path.insert(0, _os.path.join(BASE, 'src'))
exec(open(_os.path.join(BASE, 'src', 'sim.py')).read().split('if __name__')[0])
import itertools, json
T=3000; res=[]
tr=[markov_trace(T, 900+s) for s in range(3)]
mob=[a2g_trace(950+s)[0] for s in range(2)]
for m_, a_, p_ in itertools.product([0.3,0.45,0.6,0.8],[0.3,0.6,0.9],[0.1,0.3]):
    sc=[]
    for k,rates in enumerate(tr+mob):
        imgs=np.random.default_rng(k).permutation(np.tile(np.arange(NI), len(rates)//NI+1))[:len(rates)]
        sc.append(run(make_selector(alpha=a_,margin=m_,pout_max=p_),rates,imgs)['map_ontime'])
    res.append((float(np.mean(sc)),m_,a_,p_))
res.sort(reverse=True)
for r in res[:6]: print(r)
json.dump(res, open(_os.path.join(BASE, 'results', 'tuning.json'),'w'))
