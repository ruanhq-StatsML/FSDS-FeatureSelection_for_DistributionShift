"""Status by OS lock and committed keys. No state is changed by this script."""
from collect import T,active
import sqlite3,time
from contextlib import closing
busy=active()
p=T/'trees.sqlite'
count=finished=0
if p.exists():
    with closing(sqlite3.connect(p.as_uri()+'?mode=ro',uri=True,timeout=60)) as db:
        count,finished=db.execute('SELECT coalesce(sum(z),0),coalesce(sum(z=30),0) FROM (SELECT count(*) z FROM runs GROUP BY p,n,mechanism,h,scheme)').fetchone()
print('trees',('locked' if busy else 'complete' if finished==15435 else 'idle'),'paired seeds',count,'/ 463050','finished settings',finished,'/ 15435')
