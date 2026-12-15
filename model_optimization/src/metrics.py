"""CTC greedy and prefix-beam decoders plus sequence metrics."""
import math

def edit_distance(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1):cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]

def greedy_decode(logits,length,blank=0):
    path=logits[:length].argmax(-1).tolist(); out=[]; prev=None
    for token in path:
        if token!=blank and token!=prev:out.append(token)
        prev=token
    return out

def _logadd(a,b):
    if a==-math.inf:return b
    if b==-math.inf:return a
    m=max(a,b);return m+math.log(math.exp(a-m)+math.exp(b-m))

def prefix_beam_decode(log_probs,length,beam_width=10,blank=0):
    """Standard CTC prefix beam search; blank/repeat transitions are explicit."""
    beams={(): (0.,-math.inf)}
    for row in log_probs[:length].tolist():
        nxt={}
        def add(prefix,pb,pnb):
            old=nxt.get(prefix,(-math.inf,-math.inf));nxt[prefix]=(_logadd(old[0],pb),_logadd(old[1],pnb))
        top=sorted(range(len(row)),key=row.__getitem__,reverse=True)[:max(beam_width*2,beam_width)]
        if blank not in top:top.append(blank)
        for prefix,(pb,pnb) in beams.items():
            total=_logadd(pb,pnb);add(prefix,total+row[blank],-math.inf)
            for token in top:
                if token==blank:continue
                if prefix and token==prefix[-1]:
                    add(prefix,-math.inf,pnb+row[token])
                    add(prefix+(token,),-math.inf,pb+row[token])
                else:add(prefix+(token,),-math.inf,total+row[token])
        beams=dict(sorted(nxt.items(),key=lambda kv:_logadd(*kv[1]),reverse=True)[:beam_width])
    return list(max(beams,key=lambda p:_logadd(*beams[p])))

def score_sequences(refs,hyps):
    s=i=d=n=char_edits=char_n=exact=tp=fp=fn=0
    for ref,hyp in zip(refs,hyps):
        # WER edit breakdown with deterministic DP.
        dp=[[0]*(len(hyp)+1) for _ in range(len(ref)+1)]
        for r in range(len(ref)+1):dp[r][0]=r
        for c in range(len(hyp)+1):dp[0][c]=c
        for r in range(1,len(ref)+1):
            for c in range(1,len(hyp)+1):dp[r][c]=min(dp[r-1][c]+1,dp[r][c-1]+1,dp[r-1][c-1]+(ref[r-1]!=hyp[c-1]))
        r,c=len(ref),len(hyp)
        while r or c:
            if r and c and ref[r-1]==hyp[c-1]:tp+=1;r-=1;c-=1
            elif r and c and dp[r][c]==dp[r-1][c-1]+1:s+=1;fp+=1;fn+=1;r-=1;c-=1
            elif c and dp[r][c]==dp[r][c-1]+1:i+=1;fp+=1;c-=1
            else:d+=1;fn+=1;r-=1
        n+=len(ref); exact+=int(ref==hyp)
        rt=' '.join(ref);ht=' '.join(hyp);char_edits+=edit_distance(rt,ht);char_n+=len(rt)
    wer=(s+i+d)/max(n,1);cer=char_edits/max(char_n,1)
    precision=tp/max(tp+fp,1);recall=tp/max(tp+fn,1);f1=2*precision*recall/max(precision+recall,1e-12)
    return {'wer':wer,'cer':cer,'sequence_accuracy':exact/max(len(refs),1),'gloss_accuracy_1_minus_wer':1-wer,'precision_micro_edit_aligned':precision,'recall_micro_edit_aligned':recall,'f1_micro_edit_aligned':f1,'substitutions':s,'insertions':i,'deletions':d,'matches':tp,'false_positives':fp,'false_negatives':fn,'reference_glosses':n,'reference_characters':char_n,'samples':len(refs)}

def aligned_gloss_confusion(refs,hyps,vocab):
    """Levenshtein-aligned token confusion with explicit INSERT/DELETE bins."""
    tokens=[t for t,i in sorted(vocab.items(),key=lambda kv:kv[1]) if t!='<blank>']
    ids={t:i for i,t in enumerate(tokens)};ins=len(tokens);dele=ins+1
    matrix=[[0 for _ in range(len(tokens)+2)] for _ in range(len(tokens)+2)]
    for ref,hyp in zip(refs,hyps):
        nr,nc=len(ref),len(hyp);dp=[[0]*(nc+1) for _ in range(nr+1)]
        for r in range(nr+1):dp[r][0]=r
        for c in range(nc+1):dp[0][c]=c
        for r in range(1,nr+1):
            for c in range(1,nc+1):dp[r][c]=min(dp[r-1][c]+1,dp[r][c-1]+1,dp[r-1][c-1]+(ref[r-1]!=hyp[c-1]))
        r,c=nr,nc
        while r or c:
            if r and c and ref[r-1]==hyp[c-1]:matrix[ids[ref[r-1]]][ids[hyp[c-1]]]+=1;r-=1;c-=1
            elif r and c and dp[r][c]==dp[r-1][c-1]+1:matrix[ids[ref[r-1]]][ids[hyp[c-1]]]+=1;r-=1;c-=1
            elif c and dp[r][c]==dp[r][c-1]+1:matrix[ins][ids[hyp[c-1]]]+=1;c-=1
            else:matrix[ids[ref[r-1]]][dele]+=1;r-=1
    return tokens+['<INSERT>','<DELETE>'],matrix
