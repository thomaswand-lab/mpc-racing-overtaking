import sys,ast,math
nan=float('nan')
for l in open(sys.argv[1]):
    if not l.startswith('{'): continue
    d=eval(l.strip())
    print(d.get('dnf'),d['def_mode'],d['ego_mode'],d['gap0'],d['ey0'],'pass',d['t_overtake'],'gap',round(d['final_gap'],1),'mind',d['min_dist'],'coll',d['collision_time'],'viol',d['max_viol'],'ms',d['t_ego_mean'])
