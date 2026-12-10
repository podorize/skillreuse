# Apresentação — Grupo 11 (Pedro e Rafael)

**Trabalho:** O texto de um agent skill prevê sua replicação? Um estudo preditivo com dados do GitSkills

**Formato:** 8 min de apresentação + 4 min de perguntas.
**Meta de fala:** cerca de 5:50, deixando uns 2 min de folga para pausas e transições. São 13 slides principais e um apêndice com 15 slides (14 a 28), usado só nas perguntas. A apresentação está em `apresentacao_grupo11.pptx`, com a fala de cada slide nas notas do apresentador.
**Divisão sugerida:** Pedro fica com o problema, os dados e o método (slides 1 a 7, cerca de 2:55). Rafael fica com os modelos, os resultados e a conclusão (slides 8 a 13, cerca de 2:55). A troca acontece entre a análise exploratória e a escolha do modelo.

**Convenções:** os slides são em português, com vírgula decimal (0,645). As notas são um roteiro falado de cerca de 140 palavras por minuto. Se o ensaio passar de 7:45, encurtem primeiro a parte das comparações do slide 9 ("não é só tamanho nem origem").

## Tempos

| # | Slide | Quem | Tempo | Acumulado |
|---|---|---|---|---|
| 1 | Título | Pedro | 0:10 | 0:10 |
| 2 | O que é uma skill de agente | Pedro | 0:25 | 0:35 |
| 3 | Pergunta e RQs | Pedro | 0:15 | 0:50 |
| 4 | Como medir "copiada" | Pedro | 0:40 | 1:30 |
| 5 | Dados e divisão por autor | Pedro | 0:35 | 2:05 |
| 6 | Atributos | Pedro | 0:20 | 2:25 |
| 7 | Análise exploratória | Pedro | 0:30 | 2:55 |
| 8 | Escolha do modelo | Rafael | 0:30 | 3:25 |
| 9 | RQ1: o texto prevê a cópia? | Rafael | 0:50 | 4:15 |
| 10 | Robustez | Rafael | 0:15 | 4:30 |
| 11 | RQ2: o que o modelo aprendeu | Rafael | 0:40 | 5:10 |
| 12 | Conclusão e limitações | Rafael | 0:35 | 5:45 |
| 13 | Obrigado / perguntas | Rafael | 0:05 | 5:50 |

---

## Slide 1 — Título (Pedro, 0:10)

**No slide**
- Título do trabalho
- Pedro de Paula Odorize, Rafael Borges Allgayer, INF/UFRGS
- Porto Alegre, 01 de dezembro de 2026

**Visual:** a capa do modelo CMP263, com os logos da UFRGS e do INF.

**Notas**
> Boa tarde. Sou o Pedro, este é o Rafael. Nosso trabalho investiga se o texto de uma skill de agente prevê se outros desenvolvedores vão copiá-la.

---

## Slide 2 — O que é uma skill de agente (Pedro, 0:25)

**No slide**

- Uma skill é um arquivo SKILL.md: um Markdown com nome, descrição curta e instruções que ensinam um agente a fazer uma tarefa, como revisar um pull request.
- Não há gerenciador de pacotes: quem acha uma skill útil copia o arquivo para o próprio repositório.
- Ou seja, o que se reusa aqui é texto, não código.

**Visual:** os três pontos à esquerda e, à direita, a captura de um `SKILL.md` real (Fonte: Anthropic).

**Notas**
> Primeiro, o que é uma skill. É um arquivo SKILL.md: um Markdown com nome, descrição curta e instruções que ensinam um agente a fazer uma tarefa, como revisar um pull request. Não há gerenciador de pacotes: quem acha uma skill útil copia o arquivo para o próprio repositório. Ou seja, o que se reusa aqui é texto, não código.

---

## Slide 3 — Pergunta e RQs (Pedro, 0:15)

**No slide**

- Se o reuso é de texto, o próprio texto explica esse reuso?
- **RQ1:** O texto prevê, melhor que o acaso, se a skill será copiada?
- **RQ2:** Quais características carregam esse sinal, e em que direção?

**Visual:** a pergunta em destaque e as duas RQs em cartões.

**Notas**
> Se o reuso é de texto, a pergunta natural é se o próprio texto explica esse reuso. Daí nossas duas perguntas. RQ1: o texto prevê, melhor que o acaso, se a skill será copiada? RQ2: quais características carregam esse sinal, e em que direção?

---

## Slide 4 — Como medir "copiada" (Pedro, 0:40)

**No slide**

- O problema: o GitSkills é uma fotografia de julho de 2026: mostra onde cada skill está, mas não quando chegou lá.
- Sem datas, não sabemos qual cópia é a original.
- Skills antigas tiveram mais tempo para ser copiadas.
- Há ainda autocópias e agregadores, que coletam skills em massa.
- Cartão: **Por isso, datamos cada cópia pela API do GitHub.** A primeira aparição é o T0, e o dono desse repositório é o autor. Copiada: outro desenvolvedor copia a skill, fora de agregadores, em até W dias após o T0. O valor de W vem dos próprios dados.

**Visual:** duas colunas: o problema à esquerda e, à direita, um cartão com a solução e a definição de "copiada".

**Notas**
> Para responder, primeiro precisamos definir o que é ser copiada. O GitSkills é uma fotografia de julho de 2026: mostra onde cada skill está, mas não quando chegou lá. Sem datas, não sabemos qual cópia é a original, e skills antigas tiveram mais tempo para ser copiadas. Há ainda autocópias e agregadores, que coletam skills em massa. Por isso, datamos cada cópia pela API do GitHub: a primeira aparição é o T0, e o dono desse repositório é o autor. Uma skill é copiada se outro desenvolvedor a copia, fora de agregadores, em até W dias após o T0. O valor de W, como vamos ver, vem dos próprios dados.

---

## Slide 5 — Dados e divisão por autor (Pedro, 0:35)

**No slide**

- Funil: 3,8 mi arquivos SKILL.md no GitHub → 1,88 mi skills distintas (cópias idênticas agrupadas) → 1,16 mi com cópia fora de agregadores → 150 mil amostra sorteada (≈ 7 h de API) → 135 mil com cópias datadas
- Agregador: repositório com 100 ou mais skills; ficamos com 1,16 milhão de skills com cópia fora deles.
- Datar tudo levaria mais de dois dias: sorteamos 150 mil, e cerca de 135 mil tinham cópias datadas.
- Dividimos por autor: 70% dos autores para desenvolvimento e 30% para o holdout, o conjunto de teste, que só abrimos no final.
- Assim, o modelo não aprende a reconhecer autores.
- Barras: Desenvolvimento · 70% dos autores · 94.683 skills | Holdout · 30% · 40.649

**Visual:** um funil horizontal com os números e, abaixo, uma barra 70/30 rotulada "por autor".

**Notas**
> Com essa definição, montamos os dados. Partimos de 3,8 milhões de arquivos, ou 1,88 milhão de skills distintas. Agregador é um repositório com 100 ou mais skills; ficamos com 1,16 milhão de skills com cópia fora deles. Como datar tudo levaria mais de dois dias, sorteamos 150 mil, e cerca de 135 mil tinham cópias datadas. Então dividimos por autor: 70% dos autores para desenvolvimento e 30% para o holdout, o conjunto de teste, que só abrimos no final. Assim, o modelo não aprende a reconhecer autores.

---

## Slide 6 — Atributos (Pedro, 0:20)

**No slide**

- De cada skill, o modelo lê só o SKILL.md: 27 atributos em seis famílias: tamanho, estilo, estrutura Markdown, código, links e front matter, o cabeçalho com nome e descrição.
- Como controle, criamos um modelo do repositório de origem, incluindo a popularidade, para testar se o texto não é só reflexo de onde a skill foi publicada.

**Visual:** seis blocos com o nome da família e o número de atributos, e um bloco separado em cinza para o controle.

**Notas**
> De cada skill, o modelo lê só o SKILL.md: 27 atributos em seis famílias, que são tamanho, estilo, estrutura Markdown, código, links e front matter, o cabeçalho com nome e descrição. Como controle, criamos um modelo do repositório de origem, incluindo a popularidade, para testar se o texto não é só reflexo de onde a skill foi publicada.

---

## Slide 7 — Análise exploratória (Pedro, 0:30)

**No slide**

- Antes de modelar: análise exploratória, só no desenvolvimento.
- Primeiro, ela fixou W: as cópias são rápidas, com mediana de 10,5 dias, e 60 dias capturam quase 90% das primeiras cópias.
- Com W = 60: ficam 48 mil skills no desenvolvimento e 20 mil no holdout, e só 7,7% são copiadas.
- Segundo, os atributos são assimétricos e redundantes: aplicamos log e ficamos com 22.

**Visual:** o painel (a) da Figura 2 (`figures/report_eda.png`), a curva acumulada com a marca de 60 dias.

**Notas**
> Antes de modelar, fizemos a análise exploratória, só no desenvolvimento. Primeiro, ela fixou W: as cópias são rápidas, com mediana de dez dias e meio, e 60 dias capturam quase 90% das primeiras cópias. Com W igual a 60, ficam 48 mil skills no desenvolvimento e 20 mil no holdout, e só 7,7% são copiadas. Segundo, os atributos são assimétricos e redundantes: aplicamos log e ficamos com 22.

---

## Slide 8 — Escolha do modelo (Rafael, 0:30)

**No slide**

- Para escolher o modelo: comparamos sete algoritmos com validação cruzada agrupada por autor e ajustamos os três melhores.
- Boosting 0,657 e regressão logística 0,645: a diferença não foi significativa depois da correção de Holm.
- Pela regra definida antes, ficamos com a mais rápida: a regressão logística.
- Se um modelo linear empata com árvores, o sinal não depende de interações complexas.

**Visual:** os boxplots de seleção de modelo do modelo CMP263 (spot-check e ajuste aninhado), com os valores de AUC ao lado.

**Notas**
> Para escolher o modelo, comparamos sete algoritmos com validação cruzada agrupada por autor e ajustamos os três melhores. O boosting chegou a 0,657 e a regressão logística a 0,645, mas a diferença não foi significativa depois da correção de Holm. Pela regra definida antes, ficamos com a mais rápida: a regressão logística. E, se um modelo linear empata com árvores, o sinal não depende de interações complexas.

---

## Slide 9 — RQ1: o texto prevê a cópia? (Rafael, 0:50)

**No slide**

- Então abrimos o holdout: com 20 mil skills de autores nunca vistos, o modelo manteve a AUC de 0,645 (IC 0,624 a 0,666).
- Dada uma skill copiada e uma não copiada, ele dá nota maior à copiada em cerca de 65% das vezes. RQ1: sim.
- Não é só tamanho nem origem: só com tamanho, a AUC é 0,595; o texto eleva o modelo do repositório de 0,685 para 0,734.
- Mas ele não é um bom classificador: com o limiar de 0,07, escolhido no desenvolvimento para equilibrar copiadas e não copiadas, a sensibilidade é de 71%, mas a precisão é só de 10,6%, pouco acima dos 7,8% do acaso.
- Cartão: **Ranking, não classificador** Ele serve para ordenar o que olhar primeiro, não para decidir sozinho.

**Visual:** as curvas ROC dos quatro modelos (painel a da Figura 6) e, abaixo, um cartão "Ranking, não classificador". A matriz de confusão fica no apêndice (slide 22, A8).

**Notas**
> Então abrimos o holdout. Com 20 mil skills de autores nunca vistos, o modelo manteve a AUC de 0,645, com intervalo de 0,624 a 0,666: dada uma skill copiada e uma não copiada, ele dá nota maior à copiada em cerca de 65% das vezes. A resposta à RQ1 é sim. E não é só tamanho nem origem: só com tamanho, a AUC é 0,595, e o texto eleva o modelo do repositório de 0,685 para 0,734. Mas ele não é um bom classificador: com o limiar de 0,07, escolhido no desenvolvimento para equilibrar copiadas e não copiadas, a sensibilidade é de 71%, mas a precisão é só de 10,6%, pouco acima dos 7,8% do acaso. Ele serve para ordenar o que olhar primeiro, não para decidir sozinho.

---

## Slide 10 — Robustez (Rafael, 0:15)

**No slide**

- Tabela com as seis análises de robustez (AUC e IC 95%)
- E esse resultado não depende das nossas escolhas.
- Com W de 30 ou 90 dias em vez de 60, outro limite de agregador ou sem excluí-los, a AUC fica entre 0,633 e 0,653.

**Visual:** a tabela acima, com a análise principal em negrito.

**Notas**
> E esse resultado não depende das nossas escolhas. Com W de 30 ou 90 dias em vez de 60, outro limite de agregador ou sem excluí-los, a AUC fica entre 0,633 e 0,653.

---

## Slide 11 — RQ2: o que o modelo aprendeu (Rafael, 0:40)

**No slide**

- Respondida a RQ1, a RQ2 pergunta o que o modelo aprendeu.
- Embaralhamos cada família e medimos a queda da AUC: o estilo de escrita é a mais importante, com o dobro do efeito do tamanho, e lidera nos nove folds.
- Pelo SHAP, puxam a previsão para a cópia: mais sentenças, sentenças e palavras mais longas e front matter válido.
- Puxam para longe: vocabulário variado e descrição ausente.
- Inversão: sozinhos, mais cabeçalhos e código parecem ajudar; com a mesma quantidade de prosa, atrapalham.
- Cartão: **Ou seja, as skills copiadas parecem explicações,** não notas de um projeto.

**Visual:** o painel (a) da Figura 7 (`figures/report_importance.png`, famílias) à direita e, abaixo, um cartão com "As skills copiadas parecem explicações".

**Notas**
> Respondida a RQ1, a RQ2 pergunta o que o modelo aprendeu. Embaralhamos cada família de atributos e medimos a queda da AUC: o estilo de escrita é a mais importante, com o dobro do efeito do tamanho, e lidera nos nove folds. Pelo SHAP, mais sentenças, sentenças e palavras mais longas e front matter válido puxam a previsão para a cópia; vocabulário variado e descrição ausente puxam para longe. E há uma inversão: sozinhos, mais cabeçalhos e código parecem ajudar, mas, com a mesma quantidade de prosa, atrapalham. Ou seja, as skills copiadas parecem explicações, não notas de um projeto.

---

## Slide 12 — Conclusão e limitações (Rafael, 0:35)

**No slide**

- **As duas perguntas:** O texto prevê a cópia de forma real, mas modesta. O sinal vem do estilo. É associação, não causa.
- **Limitações:** Uma cópia não prova uso nem qualidade. Só vemos cópias que existiam em julho. O estilo pode refletir a procedência, inclusive texto gerado por LLM.
- **Para quem pesquisa:** Conte só cópias de outras contas. Separe agregadores. Date as cópias.
- O texto não diz o que torna uma skill boa, só quais tendem a ser replicadas.

**Visual:** três cartões (o que encontramos, limitações, lições) e a frase final embaixo.

**Notas**
> Voltando às duas perguntas: o texto prevê a cópia de forma real, mas modesta, e o sinal vem do estilo. É associação, não causa. Uma cópia não prova uso nem qualidade, só vemos cópias que existiam em julho, e o estilo pode refletir a procedência, inclusive texto gerado por LLM. Para quem pesquisa com esses dados: conte só cópias de outras contas, separe agregadores e date as cópias. O texto não diz o que torna uma skill boa, só quais tendem a ser replicadas.

---

## Slide 13 — Obrigado / perguntas (Rafael, 0:05)

**No slide:** "Muito Obrigado!", os nomes e "Porto Alegre 2026".

**Notas**
> Obrigado.

---

## Apêndice (só para perguntas)

O apêndice vem depois do "Muito Obrigado!" e ocupa os slides 14 a 28. Cada slide responde a uma pergunta provável e tem o título no formato "A1 – pergunta", para ser achado rápido. O slide 14 é um índice com o número de cada slide do apêndice. No PowerPoint, durante a apresentação, basta digitar o número do slide e apertar Enter para ir direto a ele.

A ordem segue a da apresentação: primeiro dados e método (A1 a A6), depois resultados e discussão (A7 a A14). Quem responde é quem apresentou a parte correspondente: Pedro de A1 a A4, Rafael de A5 a A14.

### Índice

| Slide | Apêndice | Pergunta |
|---|---|---|
| 15 | A1 | Como as cópias foram datadas? |
| 16 | A2 | Como evitamos vazamento? |
| 17 | A3 | Como foi o pré-processamento? |
| 18 | A4 | Por que 22 atributos? |
| 19 | A5 | Por que regressão logística e não boosting? |
| 20 | A6 | Como foram os testes estatísticos? |
| 21 | A7 | O AUC de 0,645 é baixo? |
| 22 | A8 | Como o modelo se comporta na prática? |
| 23 | A9 | Qual atributo isolado importa mais? |
| 24 | A10 | Como cada atributo age? |
| 25 | A11 | Por que alguns efeitos se invertem? |
| 26 | A12 | Não pode ser outra coisa? |
| 27 | A13 | Quais são as limitações e os próximos passos? |
| 28 | A14 | Dá para reproduzir? |

---

### Slide 14 — Índice do apêndice

**No slide:** as 14 perguntas em duas colunas ("Dados e método" e "Resultados e discussão"), cada uma com o número do slide em destaque, e a dica "digite o número do slide e Enter".

**Uso:** se a pergunta não for exatamente uma destas, voltem a este slide e escolham a mais próxima.

---

### Slide 15 — A1. Como as cópias foram datadas? (Pedro)

**Perguntas que levam aqui:** "Como vocês sabem quem é o autor?", "E os forks?", "Quantas cópias não deu para datar?", "Por que só 150 mil skills?"

**No slide**
- Chegada de uma cópia = primeiro commit em que o arquivo tem exatamente o texto da skill
- Repositório clonado herda o histórico antigo; nesse caso, a chegada é a data de criação do repositório
- 198.579 das 223.261 cópias fora de agregadores foram datadas (88,9%); quase todo o resto estava em repositórios apagados ou privados (9,4%)
- Datar os 1,16 milhão de skills levaria mais de dois dias; a amostra de 150 mil levou cerca de 7 h
- Painel (c) da Figura 2 (resultado da datação)

**Resposta**
> Para cada cópia, pedimos à API do GitHub o histórico do arquivo e pegamos o primeiro commit em que ele tinha exatamente o texto da skill. Se o repositório foi criado clonando outro, ele herda o histórico antigo, então usamos a data de criação do repositório. Conseguimos datar 88,9% das cópias fora de agregadores; quase todo o resto estava em repositórios apagados ou privados depois de julho.

---

### Slide 16 — A2. Como evitamos vazamento? (Pedro)

**Perguntas que levam aqui:** "O modelo não pode estar decorando?", "O teste foi mesmo independente?"

**No slide**
- Figura 1 (fluxo do estudo), com o holdout em azul
- Divisão por autor antes de qualquer análise
- Exploração, pré-processamento e escolha do modelo só no desenvolvimento
- Pré-processamento ajustado dentro de cada fold (pipelines)
- Modelos e limiar salvos com hash antes de abrir o holdout, usado uma única vez

**Resposta**
> A divisão por autor foi feita antes de qualquer análise, e toda a exploração, o pré-processamento e a escolha do modelo usaram só o desenvolvimento. O pré-processamento é ajustado dentro de cada fold, em pipelines. O plano foi escrito antes de treinar, e os modelos e o limiar foram salvos com hash antes de abrir o holdout, que foi usado uma única vez.

---

### Slide 17 — A3. Como foi o pré-processamento? (Pedro)

**Perguntas que levam aqui:** "Como trataram os outliers?", "E o desbalanceamento?", "Normalizaram os dados?"

**No slide:** a Tabela 2 do artigo (etapa, decisão e motivo).

**Resposta**
> Cada decisão veio de um achado da análise exploratória, com regras escritas antes. Os valores faltantes são raros, 0,02%. Mantivemos os outliers, porque são skills reais, e aplicamos log nos modelos sensíveis à escala. Não reamostramos: o peso de classe foi um hiperparâmetro, e a métrica principal, a AUC, não depende de limiar.

---

### Slide 18 — A4. Por que 22 atributos? (Pedro)

**Perguntas que levam aqui:** "Por que removeram atributos?", "Os atributos não são redundantes?"

**No slide:** a Figura 3 do artigo (assimetria e correlação) e um resumo à esquerda.

**Resposta**
> Vinte e um dos 27 atributos têm assimetria acima de 2; o caso extremo é o tamanho médio de palavra, por causa de arquivos que nem são prosa. E oito pares têm correlação de Spearman acima de 0,95, quase todos medidas de tamanho. Tiramos cinco colunas: palavras, palavras únicas, tamanho do corpo, linhas não vazias e nome ausente, que duplica o front matter inválido. Restaram 22.

---

### Slide 19 — A5. Por que regressão logística e não boosting? (Rafael)

**Perguntas que levam aqui:** "O boosting não foi melhor?", "Por que k-NN e árvore foram tão mal?"

**No slide**
- Tabela 3 do artigo: AUC no spot-check e no ajuste aninhado
- Diferença de 0,012 (IC 95% [−0,004; 0,028]); nenhuma comparação significativa após Holm (p ajustado ≥ 0,19)
- Regra fixada antes: entre empatadas, a mais rápida
- k-NN e árvore sofreram com os hiperparâmetros padrão

**Resposta**
> O boosting ajustado ficou 0,012 acima da regressão logística padrão, mas o intervalo vai de menos 0,004 a 0,028, e nenhuma comparação foi significativa depois de Holm. A regra fixada antes manda escolher a mais rápida entre as empatadas. Perdemos cerca de 0,01 de AUC e ganhamos um modelo que dá para ler diretamente. k-NN e árvore ficaram por último por causa dos padrões: cinco vizinhos geram muitos empates, e a árvore sem limite de profundidade decora o treino.

---

### Slide 20 — A6. Como foram os testes estatísticos? (Rafael)

**Perguntas que levam aqui:** "Como sabem que a diferença é significativa?", "De onde vêm os intervalos?", "Como escolheram o limiar?"

**No slide**
- Comparar modelos: validação cruzada 3 × 3 agrupada por autor (9 estimativas), correção de Nadeau–Bengio e de Holm
- Avaliar no holdout: bootstrap por autor (2.000 amostras); critérios fixados antes para a RQ1 e para o controle
- Limiar 0,07, escolhido no desenvolvimento por acurácia balanceada

**Resposta**
> Cada configuração tem nove estimativas: três folds repetidos três vezes, agrupados por autor. Como os conjuntos de treino se sobrepõem, um teste pareado comum seria otimista, então usamos a correção de Nadeau–Bengio, e Holm para as várias comparações. No holdout, os intervalos vêm de 2.000 amostras de bootstrap por autor, porque skills do mesmo autor não são independentes.

---

### Slide 21 — A7. O AUC de 0,645 é baixo? (Rafael)

**Perguntas que levam aqui:** "Esse resultado não é fraco?", "Qual a diferença para o modelo do repositório?"

**No slide:** a Tabela 4 do artigo (os quatro modelos finais), os ganhos +0,050 e +0,049 e a conclusão da RQ1.

**Resposta**
> É modesto, e dizemos isso. Mas é estável: fica acima de 0,5 em todas as análises, supera o modelo só de tamanho em 0,050 e acrescenta 0,049 ao modelo do repositório. A PR AUC é 1,7 vez a prevalência. O modelo serve para ordenar o que olhar primeiro, não para decidir sozinho.

---

### Slide 22 — A8. Como o modelo se comporta na prática? (Rafael)

**Perguntas que levam aqui:** "Qual a precisão?", "Quantas skills ele acerta?"

**No slide:** a Figura 6 do artigo (curvas ROC, precisão-revocação e matriz de confusão).

**Resposta**
> Com o limiar 0,07, escolhido no desenvolvimento, o modelo sinaliza 10.761 skills do holdout e captura 1.137 das 1.594 copiadas, um recall de 71%. Mas só 10,6% das sinalizadas foram copiadas. As probabilidades ficam perto da média: ele separa as skills, mas nunca encontra uma muito provável de ser copiada.

---

### Slide 23 — A9. Qual atributo isolado importa mais? (Rafael)

**Perguntas que levam aqui:** "E por atributo, não por família?", "Por que tamanho importa menos que sentenças?"

**No slide:** a Figura 7 do artigo (importância por família e os 10 atributos mais importantes).

**Resposta**
> O atributo isolado mais importante é o número de sentenças, com queda de 0,074. Depois vêm diversidade lexical, palavras por sentença, tamanho médio de palavra e front matter válido. A família tamanho importa menos que o número de sentenças sozinho porque seus atributos, correlacionados, agem em direções opostas e se cancelam quando embaralhados juntos.

---

### Slide 24 — A10. Como cada atributo age? (Rafael)

**Perguntas que levam aqui:** "O efeito é linear?", "Quanto vale ter um front matter válido?"

**No slide:** a Figura 8 do artigo (valores SHAP e dependência dos cinco atributos principais).

**Resposta**
> Mais sentenças ajudam muito em textos curtos, e o ganho estabiliza perto de 50 sentenças. O efeito da diversidade lexical é linear: quanto mais variado o vocabulário, menos cópia. E um front matter inválido reduz o log-odds em cerca de 0,9 em relação a um válido.

---

### Slide 25 — A11. Por que alguns efeitos se invertem? (Rafael)

**Perguntas que levam aqui:** "Textos longos são mais ou menos copiados?", "Por que a tabela e o modelo discordam?"

**No slide:** dois cartões (atributo isolado e modelo) e o perfil das skills mais e menos copiadas.

**Resposta**
> As duas visões estão corretas, porque respondem perguntas diferentes. A tabela compara skills que diferem em tudo: textos longos também têm mais sentenças. O modelo compara skills com a mesma quantidade de prosa. Entre essas, mais caracteres, cabeçalhos e código indicam um texto denso e técnico, que é menos copiado.

---

### Slide 26 — A12. Não pode ser outra coisa? (Rafael)

**Perguntas que levam aqui:** "Não é só o repositório famoso?", "Não é texto de LLM?", "Por que não usaram as estrelas em T0?"

**No slide:** o que os resultados significam e três explicações alternativas (repositório, estilo, texto gerado por LLM).

**Resposta**
> Consideramos três explicações. O efeito do repositório: o texto ainda soma 0,049 a um modelo que conhece o repositório, inclusive a popularidade medida depois. O estilo da casa: skills que viajam juntas podem compartilhar um estilo; o modelo prevê skills futuras, mas não descartamos isso. E texto gerado por LLM, que o GitSkills não registra.

Se a pergunta for sobre estrelas em T0: a API do GitHub não informa quando cada estrela foi dada, então usamos as de julho de 2026, medidas depois das cópias. Isso favorece o repositório, e mesmo assim o texto acrescenta informação.

---

### Slide 27 — A13. Quais são as limitações e os próximos passos? (Rafael)

**Perguntas que levam aqui:** "Uma cópia significa uso?", "O que fariam a seguir?"

**No slide:** dois cartões (limitações e possibilidades futuras).

**Resposta**
> Cópia por outra conta não garante uso nem qualidade, e várias contas da mesma pessoa contam como desenvolvedores diferentes. Só vemos cópias que existiam em julho de 2026, então o número de copiadas é um limite inferior. Como próximos passos: agrupar quase-duplicatas, acompanhar por mais tempo, registrar autoria e ferramenta, e testar experimentos que mudem a escrita.

---

### Slide 28 — A14. Dá para reproduzir? (Rafael)

**Perguntas que levam aqui:** "O código está disponível?", "Quanto tempo leva para reproduzir?"

**No slide**
- Quatro níveis, um comando cada: `make verify`, `make rerun`, `make rebuild`, `make from-scratch`
- O que está no repositório: código, datas coletadas, tabela do estudo, modelos treinados e resultados
- GitSkills em revisão fixa (verificada por SHA-256), dependências fixadas em `uv.lock`, sementes fixas
- Notebook no Colab que segue o artigo seção a seção

**Resposta**
> Sim. O repositório tem o código, as datas já coletadas, a tabela do estudo e os modelos treinados. O make verify confere todos os números do artigo em menos de um minuto, e o make rerun refaz a análise em cerca de 20 minutos. Também há um notebook no Colab que segue o artigo seção a seção.

---

### Perguntas que voltam a um slide principal

- **"Por que 60 dias? E por que 100 skills para agregador?"** → slide 10 (robustez). Com 30 ou 90 dias, com limite de 500 skills ou sem excluir agregadores, a AUC fica entre 0,633 e 0,653.
- **"Por que o boosting não foi escolhido?"** → slide 8, e A5 para o detalhe.
- **"O texto não é só tamanho?"** → slide 9 (o modelo só com tamanho fica em 0,595).

### Perguntas sem slide

- **E skills editadas?** Comparamos conteúdo exato, então uma skill editada vira outra skill. Agrupar quase-duplicatas é trabalho futuro.
- **Instaladores contam como adoção?** Sim, porque alguém escolheu instalar. Mas estar no catálogo de um instalador dá uma vantagem que o texto não explica.
- **Por que não usar embeddings ou um LLM?** Escolhemos atributos interpretáveis para responder à RQ2. Representações mais ricas são trabalho futuro.
