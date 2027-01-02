from engine import *
def tasks():
    return [(s,t[1],'clean',t[3]) for s in ['pools','extra','uhd'] for t in task_list(s) if t[2]=='shuffle']
if __name__=='__main__':
    start=time.time()
    for t in tasks():
        for j in range(10 if t[0]=='uhd' else 5):draw((t,j))
        print(t,round(time.time()-start,2),flush=True)
