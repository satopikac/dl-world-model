import typst
try:
 doc,w=typst.compile_with_warnings('main.typ',root='.')
 open('main.pdf','wb').write(doc)
 for msg in list(dict.fromkeys(str(x) for x in w))[:10]:print(msg)
except Exception as e:
 print(e,getattr(e,'diagnostic',''));raise
