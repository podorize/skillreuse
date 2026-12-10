# Revisão crítica para submissão

## Correções já aplicadas ao artigo

1. **Cronologia das hipóteses.** H1 e a comparação com o controle de origem sem popularidade pertencem à avaliação planejada. Estrelas e forks no retrato foram incluídos *depois*, em uma análise do mesmo holdout. O artigo apresenta o ganho 0,049 dessa análise como descritivo, sem reivindicar uma nova confirmação independente.
2. **Temporalidade dos atributos do repositório.** Linguagem e licença também vêm do retrato de julho. Nenhum controle de origem é inteiramente prospectivo; somente os atributos do conteúdo idêntico são fixos ao observar a primeira ocorrência.
3. **Diversidade lexical.** A medida implementada é TTR, fortemente correlacionada com comprimento (ρ = −0,856 no desenvolvimento elegível). A interpretação de “vocabulário repetitivo” foi atenuada.
4. **Texto bruto.** A contagem de frases e palavras inclui Markdown e código. O artigo não as chama de medida validada de legibilidade ou de qualidade.
5. **Cópias sem data.** O texto anterior dizia que ocorrências não datadas não influenciavam um resultado negativo; na prática, cópias não observadas podem gerar falsos negativos. A limitação foi explicitada.
6. **Controles e robustez.** O resultado principal agora mostra as seis AUCs (tamanho, texto, origem, origem + texto, origem + popularidade, origem + popularidade + texto) e distingue a análise de nomes não vistos.

## Bibliografia

`references.bib` mantém **as 36 obras** do trabalho da disciplina (a descrição bibliográfica do Claude Code foi normalizada) e acrescenta seis fontes específicas para justificar atributos de texto, o registro Zenodo do conjunto de dados e o ChatGPT, totalizando 44 entradas. O artigo cita 20 fontes diretamente relevantes. BibTeX não imprime entradas sem citação; forçar as 44 entradas com `\\nocite{*}` usaria espaço reservado aos resultados e provavelmente ultrapassaria a página adicional permitida para referências. Referências que não sustentam uma afirmação do artigo permanecem disponíveis no `.bib` sem serem citadas artificialmente.

## Verificações

- `.venv/bin/skillreuse reproduce`: quatro modelos conferidos com o holdout congelado.
- `.venv/bin/pytest -q`: 21 testes passaram.
- Classe `IEEEtran.cls` v1.8b e estilo `IEEEtran.bst` v1.14 obtidos da CTAN pelo espelho MIT, mantidos junto do fonte com suas licenças originais.
- Compilação de diagnóstico da versão atual em XDV, sem `fontenc` e com fontes substitutas, resultou em **quatro páginas totais** e 20 referências resolvidas. Isso confirma a sintaxe e os vínculos do BibTeX, mas **não valida um PDF de submissão**: o Tectonic local não possui os arquivos de fonte exigidos pelo template IEEE. É preciso compilar o fonte sem modificações em um ambiente LaTeX completo e inspecionar o PDF.

## Pendências antes do envio

1. Compilar no template IEEE completo e verificar visualmente a página das referências, a largura das três tabelas, citações, fontes incorporadas e o máximo de quatro páginas de conteúdo mais uma de referências. Um XDV com fontes substitutas não garante a mesma paginação do PDF final.
2. Definir um artefato anônimo para a revisão. O repositório e o relatório de disciplina identificam os autores, e os dados derivados contêm nomes de contas e repositórios. Revisar licenças e remover ou pseudonimizar identificadores antes de compartilhar; a chamada proíbe uso ou compartilhamento de PII ao integrar dados externos.
3. Os coautores precisam validar a interpretação da contribuição, autoria, declaração de uso de IA e política de disponibilidade de dados. A declaração foi acrescentada à seção de agradecimento conforme a política IEEE; o artigo não contém URL pública identificadora.
4. Conferir se a apresentação do trabalho em disciplina constitui publicação anterior (o manuscrito e o repositório públicos, por si só, devem ser avaliados à luz das regras do evento) e garantir que o artigo não está sob avaliação simultânea em outro venue.

Até essas verificações, o fonte é uma **versão revisada para submissão**, e não se deve chamar o PDF de pronto.
