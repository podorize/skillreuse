# Adaptação para o MSR 2027 Mining Challenge

## Tese do artigo

O estudo acrescenta **tempo e unidade de decisão** à análise de cópias do GitSkills: uma cópia exata em outro repositório, por outra conta, dentro dos mesmos 60 dias de observação. Esse desenho permite perguntar se características do texto antecedem a circulação da skill. O resultado é um sinal preditivo moderado, e a interpretação deve ficar nesse nível.

## O que mudou em relação ao trabalho da disciplina

| Texto original | Versão para o challenge |
| --- | --- |
| Relatório extenso do fluxo completo de ML e muitas figuras | Um desenho de estudo compacto, tabelas de seleção, resultado e robustez, com resultados por RQ |
| Métricas e exploração de cada atributo em detalhe | Critérios de elegibilidade, divisão por autor, controle e sensibilidade prioritários |
| Apêndices no próprio artigo | Reprodutibilidade no artefato suplementar, sem gastar páginas principais |
| Template SBC com autores e URL pessoal | IEEEtran em 10 pt, autor anônimo, sem URL identificadora |
| Conclusões sobre skills mais copiadas | Linguagem de associação e previsão de cópia exata, sem afirmar qualidade ou uso real |

Os quatro exemplos de 2026 fornecidos (impacto de agentes, inconsistência mensagem–código, genealogias de clones e qualidade de build scripts) ajudam sobretudo na forma: problema e lacuna logo no início, RQs visíveis, números principais no resumo, resultados com interpretação e limitações específicas. O template ACM usado em 2026 **não** deve ser reproduzido: a chamada de 2027 pede IEEE.

## Prioridades para uma revisão com os coautores

1. **Contribuição:** defender a datação de cópias e o teste por conta de origem como contribuição metodológica, além da AUC. A pesquisa não demonstra que a redação causa cópias.
2. **Controle temporal:** a diferença 0,049 usa popularidade do repositório medida no retrato, depois de T0. O controle prospectivo original não tinha essa variável e gerou AUC 0,617 → 0,683. Manter essa distinção explícita em resumo, tabela e discussão.
3. **Validade da cópia:** hash igual em outra conta pode vir de instalador, template ou espelho não detectado. Cópia modificada não entra; cópia não prova uso. Esta é a principal objeção substantiva provável.
4. **Interpretação:** a família “estilo” tem a maior queda por permutação, mas o atributo individual com maior queda é número de frases, classificado como tamanho. Não tratar ambos como a mesma estatística. SHAP e relações univariadas podem apontar direções diferentes por causa das correlações.
5. **Anonimato e artefato:** o repositório atual e o relatório da disciplina identificam autores. Preparar uma versão anônima e verificar tabelas derivadas, caminhos e identificadores de contas antes de vincular o artefato ao PDF. A chamada também proíbe compartilhamento ou uso de informações pessoais identificáveis ao integrar dados externos; revisar como os identificadores do GitHub foram usados e expostos na coleta antes da submissão.
6. **Página final:** conferir tipografia e limite de quatro páginas de texto + uma página de referências com a classe IEEE oficial. Após a primeira versão de cerca de 1.900 palavras resultar em três páginas, o texto foi ampliado com detalhes de coleta, seleção e robustez. A classe e o estilo BibTeX IEEE foram incorporados; uma compilação de diagnóstico em XDV com fontes substitutas deu quatro páginas totais antes da adição da referência ao Zenodo. O compilador local ainda não dispõe das fontes necessárias para produzir o PDF final.

## Números conferidos com os resultados do projeto

- 48.299 textos elegíveis no desenvolvimento e 20.564 no holdout (10.386 contas); prevalência 7,75% no holdout.
- Texto: ROC AUC 0,645 [0,624; 0,666], PR AUC 0,130; tamanho isolado: AUC 0,595.
- Controle de origem planejado: AUC 0,617; com texto: 0,683; diferença 0,066 [0,047; 0,084]. O controle retrospectivo com popularidade no retrato foi acrescentado após a primeira avaliação: AUC 0,685; com texto: 0,734; diferença descritiva 0,049 [0,035; 0,063].
- 30/90 dias: AUC 0,648/0,633; temporal: 0,634 em 6.031 textos; ocorrências totalmente datadas: 0,626.
- Estilo: queda de AUC 0,092 quando permutado; limiar 0,07 escolhido no desenvolvimento, precisão 10,6% e revocação 71,3% no holdout.

Fontes internas: `../../results/phase2/manifest.json`, `../../results/phase3/window.json`, `../../results/phase6/holdout_results.json`, `../../results/phase6/control_popularity.json` e `../../results/phase7/`.
