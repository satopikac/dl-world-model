#let cap(s)=block(width:100%,above:5pt,below:8pt,text(size:9pt,s))
#let tab(n,..cells)=block(width:100%,above:6pt,below:6pt,align(center,text(size:9pt,table(columns:n,align:center,stroke:none,inset:(x:5pt,y:3pt),table.hline(),..cells.pos(),table.hline(y:1,stroke:.45pt),table.hline()))))
