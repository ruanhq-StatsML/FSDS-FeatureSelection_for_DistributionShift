from large import *
assert len(SN)*len(P)*len(N)*len(K)*len(TYPES)==5040
g=np.random.default_rng(331)
z=g.normal(size=(90000,10))
for t in TYPES:
    a=plant(z,t);p=np.mean(a*a)
    print(t,'E[g^2] check',p,flush=True)
    assert abs(p-1)<.035
for b in (0,39):
    got=np.load(path('marginal',b,0,0))
    for j in [0,43,89,125]:
        X,S,seed,power=materialize(b,0,j);Y,ids,sg,s=base(b,0);n=len(X)//2
        assert np.array_equal(Y[:n],X[:n])
        assert set(np.flatnonzero((X!=Y).any(0)))==set(S)
        vals=small_metrics(marg(X),S,np.random.default_rng(seed+107).random(X.shape[1]))
        q=got['values'][np.where(got['indices']==j)[0][0]]
        for i,m in enumerate(METHODS['marginal']):
            np.testing.assert_allclose(q[i,:7],[vals[m][k] for k in FIELDS[:7]],rtol=1e-9,atol=1e-10)
        print(b,j,'five marginal rankings checked',power,flush=True)
