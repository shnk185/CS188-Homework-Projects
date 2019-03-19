alpha = 0.5
learn_rate = 0.5
q_value = dict()
st = ['A','B']
at = ['U','D']

# q value table
for i in st:
    for j in at:
        q_value[(i,j)] = 0
#print(q_value)


# t value table
t_value = dict()
for i in st:
    for j in at:
        for k in st:
            t_value[(i,j,k)] = 0
#print(t_value)

# occurence table of state action
sta_occ = dict()
for i in st:
    for j in at:
        sta_occ[(i,j)] = 0

# occurence table of state action next state
stanxt_occ = dict()
for i in st:
    for j in at:
        for k in st:
            stanxt_occ[(i,j,k)] = 0


# no of episodes
n = int(input())

for i in range(n):
    # Q1
    e_st, e_at, e_nst, e_rt = input().split()
    e_rt = int(e_rt)

    max_value = 0
    for j in q_value.keys():
        if j[0] == e_nst:
            max_value = max(max_value, q_value[j])

    q_value[(e_st,e_at)] = (1-alpha)*(q_value[e_st,e_at]) + alpha*(e_rt+learn_rate*max_value)
    
    # Q2
    sta_occ[e_st, e_at] += 1
    stanxt_occ[e_st, e_at, e_nst] += 1

# calculate t values
for i in stanxt_occ.keys():
    if sta_occ[(i[0],i[1])] != 0:
        t_value[i] = stanxt_occ[i] / sta_occ[(i[0],i[1])]
    
# Q1 answer    
print(q_value)

# Q2 answer
print(t_value)
