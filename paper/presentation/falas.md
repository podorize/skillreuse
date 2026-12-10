# Falas por slide — Grupo 11 (Pedro e Rafael)

Tempo total previsto: cerca de 5:50. A troca de Pedro para Rafael acontece entre os slides 7 e 8.

## Slide 1 — Título
**Pedro · 0:10**

Boa tarde. Sou o Pedro, este é o Rafael. Nosso trabalho investiga se o texto de uma skill de agente prevê se outros desenvolvedores vão copiá-la.

## Slide 2 — O que é uma skill de agente
**Pedro · 0:25**

Primeiro, o que é uma skill. É um arquivo SKILL.md: um Markdown com nome, descrição curta e instruções que ensinam um agente a fazer uma tarefa, como revisar um pull request. Não há gerenciador de pacotes: quem acha uma skill útil copia o arquivo para o próprio repositório. Ou seja, o que se reusa aqui é texto, não código.

## Slide 3 — Pergunta e RQs
**Pedro · 0:15**

Se o reuso é de texto, a pergunta natural é se o próprio texto explica esse reuso. Daí nossas duas perguntas. RQ1: o texto prevê, melhor que o acaso, se a skill será copiada? RQ2: quais características carregam esse sinal, e em que direção?

## Slide 4 — Como medir "copiada"
**Pedro · 0:40**

Para responder, primeiro precisamos definir o que é ser copiada. O GitSkills é uma fotografia de julho de 2026: mostra onde cada skill está, mas não quando chegou lá. Sem datas, não sabemos qual cópia é a original, e skills antigas tiveram mais tempo para ser copiadas. Há ainda autocópias e agregadores, que coletam skills em massa. Por isso, datamos cada cópia pela API do GitHub: a primeira aparição é o T0, e o dono desse repositório é o autor. Uma skill é copiada se outro desenvolvedor a copia, fora de agregadores, em até W dias após o T0. O valor de W, como vamos ver, vem dos próprios dados.

## Slide 5 — Dados e divisão por autor
**Pedro · 0:35**

Com essa definição, montamos os dados. Partimos de 3,8 milhões de arquivos, ou 1,88 milhão de skills distintas. Agregador é um repositório com 100 ou mais skills; ficamos com 1,16 milhão de skills com cópia fora deles. Como datar tudo levaria mais de dois dias, sorteamos 150 mil, e cerca de 135 mil tinham cópias datadas. Então dividimos por autor: 70% dos autores para desenvolvimento e 30% para o holdout, o conjunto de teste, que só abrimos no final. Assim, o modelo não aprende a reconhecer autores.

## Slide 6 — Atributos
**Pedro · 0:20**

De cada skill, o modelo lê só o SKILL.md: 27 atributos em seis famílias, que são tamanho, estilo, estrutura Markdown, código, links e front matter, o cabeçalho com nome e descrição. Como controle, criamos um modelo do repositório de origem, incluindo a popularidade, para testar se o texto não é só reflexo de onde a skill foi publicada.

## Slide 7 — Análise exploratória
**Pedro · 0:30**

Antes de modelar, fizemos a análise exploratória, só no desenvolvimento. Primeiro, ela fixou W: as cópias são rápidas, com mediana de dez dias e meio, e 60 dias capturam quase 90% das primeiras cópias. Com W igual a 60, ficam 48 mil skills no desenvolvimento e 20 mil no holdout, e só 7,7% são copiadas. Segundo, os atributos são assimétricos e redundantes: aplicamos log e ficamos com 22.

## Slide 8 — Escolha do modelo
**Rafael · 0:30**

Para escolher o modelo, comparamos sete algoritmos com validação cruzada agrupada por autor e ajustamos os três melhores. O boosting chegou a 0,657 e a regressão logística a 0,645, mas a diferença não foi significativa depois da correção de Holm. Pela regra definida antes, ficamos com a mais rápida: a regressão logística. E, se um modelo linear empata com árvores, o sinal não depende de interações complexas.

## Slide 9 — RQ1: o texto prevê a cópia?
**Rafael · 0:50**

Então abrimos o holdout. Com 20 mil skills de autores nunca vistos, o modelo manteve a AUC de 0,645, com intervalo de 0,624 a 0,666: dada uma skill copiada e uma não copiada, ele dá nota maior à copiada em cerca de 65% das vezes. A resposta à RQ1 é sim. E não é só tamanho nem origem: só com tamanho, a AUC é 0,595, e o texto eleva o modelo do repositório de 0,685 para 0,734. Mas ele não é um bom classificador: com o limiar de 0,07, escolhido no desenvolvimento para equilibrar copiadas e não copiadas, a sensibilidade é de 71%, mas a precisão é só de 10,6%, pouco acima dos 7,8% do acaso. Ele serve para ordenar o que olhar primeiro, não para decidir sozinho.

## Slide 10 — Robustez
**Rafael · 0:15**

E esse resultado não depende das nossas escolhas. Com W de 30 ou 90 dias em vez de 60, outro limite de agregador ou sem excluí-los, a AUC fica entre 0,633 e 0,653.

## Slide 11 — RQ2: o que o modelo aprendeu
**Rafael · 0:40**

Respondida a RQ1, a RQ2 pergunta o que o modelo aprendeu. Embaralhamos cada família de atributos e medimos a queda da AUC: o estilo de escrita é a mais importante, com o dobro do efeito do tamanho, e lidera nos nove folds. Pelo SHAP, mais sentenças, sentenças e palavras mais longas e front matter válido puxam a previsão para a cópia; vocabulário variado e descrição ausente puxam para longe. E há uma inversão: sozinhos, mais cabeçalhos e código parecem ajudar, mas, com a mesma quantidade de prosa, atrapalham. Ou seja, as skills copiadas parecem explicações, não notas de um projeto.

## Slide 12 — Conclusão e limitações
**Rafael · 0:35**

Voltando às duas perguntas: o texto prevê a cópia de forma real, mas modesta, e o sinal vem do estilo. É associação, não causa. Uma cópia não prova uso nem qualidade, só vemos cópias que existiam em julho, e o estilo pode refletir a procedência, inclusive texto gerado por LLM. Para quem pesquisa com esses dados: conte só cópias de outras contas, separe agregadores e date as cópias. O texto não diz o que torna uma skill boa, só quais tendem a ser replicadas.

## Slide 13 — Obrigado / perguntas
**Rafael · 0:05**

Obrigado.

---

# Apêndice — respostas para as perguntas

Slides 14 a 28. No PowerPoint, digite o número do slide e aperte Enter para ir direto a ele.

## Slide 15 — A1. Como as cópias foram datadas?
**Pedro** · "Como vocês sabem quem é o autor?", "E os forks?", "Quantas cópias não deu para datar?", "Por que só 150 mil skills?"

Para cada cópia, pedimos à API do GitHub o histórico do arquivo e pegamos o primeiro commit em que ele tinha exatamente o texto da skill. Se o repositório foi criado clonando outro, ele herda o histórico antigo, então usamos a data de criação do repositório. Conseguimos datar 88,9% das cópias fora de agregadores; quase todo o resto estava em repositórios apagados ou privados depois de julho.

## Slide 16 — A2. Como evitamos vazamento?
**Pedro** · "O modelo não pode estar decorando?", "O teste foi mesmo independente?"

A divisão por autor foi feita antes de qualquer análise, e toda a exploração, o pré-processamento e a escolha do modelo usaram só o desenvolvimento. O pré-processamento é ajustado dentro de cada fold, em pipelines. O plano foi escrito antes de treinar, e os modelos e o limiar foram salvos com hash antes de abrir o holdout, que foi usado uma única vez.

## Slide 17 — A3. Como foi o pré-processamento?
**Pedro** · "Como trataram os outliers?", "E o desbalanceamento?", "Normalizaram os dados?"

Cada decisão veio de um achado da análise exploratória, com regras escritas antes. Os valores faltantes são raros, 0,02%. Mantivemos os outliers, porque são skills reais, e aplicamos log nos modelos sensíveis à escala. Não reamostramos: o peso de classe foi um hiperparâmetro, e a métrica principal, a AUC, não depende de limiar.

## Slide 18 — A4. Por que 22 atributos?
**Pedro** · "Por que removeram atributos?", "Os atributos não são redundantes?"

Vinte e um dos 27 atributos têm assimetria acima de 2; o caso extremo é o tamanho médio de palavra, por causa de arquivos que nem são prosa. E oito pares têm correlação de Spearman acima de 0,95, quase todos medidas de tamanho. Tiramos cinco colunas: palavras, palavras únicas, tamanho do corpo, linhas não vazias e nome ausente, que duplica o front matter inválido. Restaram 22.

## Slide 19 — A5. Por que regressão logística e não boosting?
**Rafael** · "O boosting não foi melhor?", "Por que k-NN e árvore foram tão mal?"

O boosting ajustado ficou 0,012 acima da regressão logística padrão, mas o intervalo vai de menos 0,004 a 0,028, e nenhuma comparação foi significativa depois de Holm. A regra fixada antes manda escolher a mais rápida entre as empatadas. Perdemos cerca de 0,01 de AUC e ganhamos um modelo que dá para ler diretamente. k-NN e árvore ficaram por último por causa dos padrões: cinco vizinhos geram muitos empates, e a árvore sem limite de profundidade decora o treino.

## Slide 20 — A6. Como foram os testes estatísticos?
**Rafael** · "Como sabem que a diferença é significativa?", "De onde vêm os intervalos?", "Como escolheram o limiar?"

Cada configuração tem nove estimativas: três folds repetidos três vezes, agrupados por autor. Como os conjuntos de treino se sobrepõem, um teste pareado comum seria otimista, então usamos a correção de Nadeau–Bengio, e Holm para as várias comparações. No holdout, os intervalos vêm de 2.000 amostras de bootstrap por autor, porque skills do mesmo autor não são independentes.

## Slide 21 — A7. O AUC de 0,645 é baixo?
**Rafael** · "Esse resultado não é fraco?", "Qual a diferença para o modelo do repositório?"

É modesto, e dizemos isso. Mas é estável: fica acima de 0,5 em todas as análises, supera o modelo só de tamanho em 0,050 e acrescenta 0,049 ao modelo do repositório. A PR AUC é 1,7 vez a prevalência. O modelo serve para ordenar o que olhar primeiro, não para decidir sozinho.

## Slide 22 — A8. Como o modelo se comporta na prática?
**Rafael** · "Qual a precisão?", "Quantas skills ele acerta?"

Com o limiar 0,07, escolhido no desenvolvimento, o modelo sinaliza 10.761 skills do holdout e captura 1.137 das 1.594 copiadas, um recall de 71%. Mas só 10,6% das sinalizadas foram copiadas. As probabilidades ficam perto da média: ele separa as skills, mas nunca encontra uma muito provável de ser copiada.

## Slide 23 — A9. Qual atributo isolado importa mais?
**Rafael** · "E por atributo, não por família?", "Por que tamanho importa menos que sentenças?"

O atributo isolado mais importante é o número de sentenças, com queda de 0,074. Depois vêm diversidade lexical, palavras por sentença, tamanho médio de palavra e front matter válido. A família tamanho importa menos que o número de sentenças sozinho porque seus atributos, correlacionados, agem em direções opostas e se cancelam quando embaralhados juntos.

## Slide 24 — A10. Como cada atributo age?
**Rafael** · "O efeito é linear?", "Quanto vale ter um front matter válido?"

Mais sentenças ajudam muito em textos curtos, e o ganho estabiliza perto de 50 sentenças. O efeito da diversidade lexical é linear: quanto mais variado o vocabulário, menos cópia. E um front matter inválido reduz o log-odds em cerca de 0,9 em relação a um válido.

## Slide 25 — A11. Por que alguns efeitos se invertem?
**Rafael** · "Textos longos são mais ou menos copiados?", "Por que a tabela e o modelo discordam?"

As duas visões estão corretas, porque respondem perguntas diferentes. A tabela compara skills que diferem em tudo: textos longos também têm mais sentenças. O modelo compara skills com a mesma quantidade de prosa. Entre essas, mais caracteres, cabeçalhos e código indicam um texto denso e técnico, que é menos copiado.

## Slide 26 — A12. Não pode ser outra coisa?
**Rafael** · "Não é só o repositório famoso?", "Não é texto de LLM?", "Por que não usaram as estrelas em T0?"

Consideramos três explicações. O efeito do repositório: o texto ainda soma 0,049 a um modelo que conhece o repositório, inclusive a popularidade medida depois. O estilo da casa: skills que viajam juntas podem compartilhar um estilo; o modelo prevê skills futuras, mas não descartamos isso. E texto gerado por LLM, que o GitSkills não registra.

Se a pergunta for sobre estrelas em T0: a API do GitHub não informa quando cada estrela foi dada, então usamos as de julho de 2026, medidas depois das cópias. Isso favorece o repositório, e mesmo assim o texto acrescenta informação.

## Slide 27 — A13. Quais são as limitações e os próximos passos?
**Rafael** · "Uma cópia significa uso?", "O que fariam a seguir?"

Cópia por outra conta não garante uso nem qualidade, e várias contas da mesma pessoa contam como desenvolvedores diferentes. Só vemos cópias que existiam em julho de 2026, então o número de copiadas é um limite inferior. Como próximos passos: agrupar quase-duplicatas, acompanhar por mais tempo, registrar autoria e ferramenta, e testar experimentos que mudem a escrita.

## Slide 28 — A14. Dá para reproduzir?
**Rafael** · "O código está disponível?", "Quanto tempo leva para reproduzir?"

Sim. O repositório tem o código, as datas já coletadas, a tabela do estudo e os modelos treinados. O make verify confere todos os números do artigo em menos de um minuto, e o make rerun refaz a análise em cerca de 20 minutos. Também há um notebook no Colab que segue o artigo seção a seção.
