# Neuron 1940, above tail: blind grouping by one Haiku judge

200 random tail tokens; 0 left unplaced, 0 placed twice.

| group | n | percentile median [p10, p90] | code | p5/p95 model p99.1 (p98.5-99.7) |
| --- | ---: | --- | ---: | ---: |
| prose name or title piece | 38 | p98.3 [p95.2, p99.5] | 0 | 13 |
| prose common word after verb, preposition, or determiner | 29 | p97.0 [p95.5, p98.3] | 0 | 3 |
| prose word piece | 26 | p98.4 [p96.0, p99.5] | 0 | 12 |
| number or date | 21 | p96.5 [p95.3, p98.3] | 0 | 2 |
| code docstring or comment prose | 21 | p97.1 [p95.4, p98.1] | 21 | 1 |
| code subscript or numeric literal | 16 | p96.8 [p95.1, p99.1] | 16 | 4 |
| code variable in an expression | 12 | p97.0 [p95.3, p98.8] | 12 | 3 |
| code function or identifier name | 11 | p97.0 [p95.5, p99.2] | 11 | 2 |
| prose line break | 9 | p97.1 [p96.3, p98.6] | 0 | 2 |
| code indentation or keyword start | 9 | p96.5 [p95.4, p97.6] | 9 | 1 |
| prose punctuation or possessive | 3 | p98.1 [p97.2, p98.9] | 0 | 1 |
| code table row comparison | 3 | p97.3 [p96.4, p97.8] | 3 | 0 |
| prose symbol or garbled character | 2 | p98.2 [p97.9, p98.4] | 0 | 1 |
| all | 200 | | 72 | 45 |

## prose name or title piece (38)

In prose, the marked token is a name piece or the first or middle word of a multi-token proper noun: a person, team, place, band, award, or work title (Curtis in 'goaltender Curtis', Fort in 'Fort Smith', Hall in 'Basketball Hall'). The next token continues the name.

- p98.7 (+0.708) [prose] "⟦ Metal⟧ Maniacs asked Slayer in a 2006 interview whether they would consider playing South of Heaven in the footsteps of the Still Reigning tour , to which Araya replied , " It 's becoming a trendy thing now
- p95.2 (+0.156) [prose] Chicago Review critic Ted⟦ Shen⟧ criticised the film in 2002 for its formulaic plot and " slapdash " cinematography , and noted that the film " alternates between slapstick and melodrama " .
- p98.3 (+0.521) [prose] The Bulls returned to the Delta Center for Game 6 on June 14 , 1998 , leading the series 3 – 2 .⟦ Jordan⟧ executed a series of plays , considered to be one of the greatest clutch performances in NBA Finals history .

## prose common word after verb, preposition, or determiner (29)

In prose, the marked token is an ordinary function word, verb, or adjective inside a clause, after a verb, preposition, or 'the' (to win, they won, the, with, in, on, of). It is a whole common word, not a name or word piece.

- p96.3 (+0.227) [prose] They defeated the Seattle SuperSonics 4 @-@ 2 in the NBA Finals to⟦ win⟧ their fourth championship .
- p97.5 (+0.347) [prose] At the halfway point of the season ,⟦ with⟧ the Blue Jackets barely into double digit wins with an 11 – 25 – 5 record , worst in the league , and sitting 20 points out of playoff position , Columbus fired Arniel .
- p95.7 (+0.186) [prose] The Blue Jackets ' record of 29 – 46 – 7 [ note 1 ] was⟦ the⟧ worst record in the NHL for 2011 – 12 and the first time in franchise history they finished in last place .

## prose word piece (26)

In prose, the marked token is a piece of a longer word that continues after it, usually a partial or rare word (sw|athed, substit|u|ents, Polit|iquer|ias, Cou|pled, intern|ed). The next token completes the word rather than starting a new one.

- p98.3 (+0.521) [prose] The method too has limited substrate scope , failing for any electrophiles possessing basic substit⟦u⟧ents due to competitive consumption of the carbenoid .
- p99.0 (+0.878) [prose] A few deities , such as Osiris , Ptah , and Min , have a " mummiform " appearance , with their limbs tightly⟦ sw⟧athed in cloth .
- p99.6 (+13.367) [prose] Arnold , came across the monument , which they noted was known among locals as the " Coldrum Stones " and " Druid Temple " ; according to Payne , " the huge stones were so overgrown with⟦ br⟧ambles and brushwood that they could not be discerned " .

## number or date (21)

In prose, the marked token is a digit, a year or date piece, or the space or word right before a number, year, or date (1 in '1863', 'On' before 'April 12', the space before '3960', ' ,' after '1988 – 89'). The model is predicting digits or a date.

- p95.5 (+0.173) [prose] She was powered by two @-@ shaft four @-@ cylinder vertical triple expansion engines rated at 19 @,@ ⟦8⟧00 indicated horsepower .
- p96.7 (+0.257) [prose] Cullen made his NHL debut in 1988 – 89⟦ ,⟧ appearing in 79 games with the Penguins and scoring 49 points .
- p97.3 (+0.323) [prose] Radiocarbon dating of the remains suggested Early Neolithic activity began at the site during 3980 – 3800 calibrated BCE ( 95 % probability ) or⟦ ⟧3960 – 3880 cal BCE ( 68 % probability ) , when the first human remains were buried at the site .

## code docstring or comment prose (21)

In code, the marked token is an ordinary English word inside a docstring or comment about the task (Your task is to, fewer elements, divisible by, returns, frequency). The model predicts the next word of the spec text.

- p98.3 (+0.511) [code] it returns True if there are three distinct elements in the list that ⏎     sum to⟦ zero⟧, and False otherwise.
- p97.2 (+0.303) [code] # Your code here. ⏎     # Your⟦ code⟧ here.
- p98.0 (+0.445) [code] groups = [s[(3 * i):min((3 * i + 3), len(s))] for i in range((len(s) + 2) // 3)] ⏎     # cycle elements in each group. Unless group has⟦ fewer⟧ elements than 3.

## code subscript or numeric literal (16)

In code, the marked token is an index, a numeric literal, or a bracket or comma inside a subscript, call argument, or list (xs[5], xs[0|]], numbers[i+1|], fib4(n - 4), decimal_to_binary(3|2), [2|8]). The model predicts the next index or argument token.

- p99.3 (+1.895) [code] """ ⏎     if len(string⟦)⟧ == 1:
- p99.0 (+0.920) [code] oranges = int(s.split(" ")[1]) ⏎     fruits = int⟦(s⟧.split(" ")[2])
- p98.0 (+0.441) [code] """ ⏎     return [xs[i] *⟦ i⟧ for i in range(len(xs))]

## code variable in an expression (12)

In code, the marked token is a variable or argument name used in a condition, return, assignment, or call (if q, if sum(array), groups =, len(lst1), strings). The model predicts the operator or bracket that follows.

- p98.8 (+0.719) [code] raise ValueError("xs must have largest non zero coefficient") ⏎     if⟦ xs⟧[5] > 0:
- p96.2 (+0.217) [code] """ ⏎     return [s for s in⟦ strings⟧ if s.startswith(prefix)]
- p95.3 (+0.162) [code] if xs[0] > 0: ⏎         raise ValueError("⟦xs⟧ must have largest non zero coefficient")

## code function or identifier name (11)

In code, the marked token is part of a function name, a def name, or an example call name (will_it_f|ly, is_prime, how_many|_times, next_sm|allest, fib). The next token completes the identifier or call.

- p97.4 (+0.331) [code] def string_sequence⟦(n⟧: int) -> str:
- p95.5 (+0.174) [code] Example: ⏎     will_it_f⟦ly⟧([1, 2], 5) �� False
- p97.8 (+0.392) [code] def is_prime⟦(n⟧):

## prose line break (9)

In prose, the marked token is a newline or the spaces right before a line break, at the end of a sentence or text chunk. The next token starts a new line or chunk.

- p96.4 (+0.230) [prose] Route 4 crosses into the town of East Greenwich , passing under South Road before interchanging with Route 2 at exit 6 , a partial cloverleaf interchange .⟦  ⏎ ⟧
- p98.6 (+0.657) [prose] ces , the equipment was sent down the river to Napoleon , Arkansas , and from there to Jackson Mississippi , where it was probably destroyed during the Vicksburg campaign in the early summer of 1863 .⟦  ⏎ ⟧
- p96.7 (+0.255) [prose] Even exotic animals were taken from the zoos .⟦  ⏎ ⟧

## code indentation or keyword start (9)

In code, the marked token is an indentation run, a line break, or a keyword that begins a new line or doctest output (the spaces before >>>, while, elif, or the output False/True). The model predicts the next statement, example, or return value.

- p98.6 (+0.617) [code] def string_sequence(n: int) -> str: ⏎    ⟦ """⟧ Return a string containing space-delimited numbers starting from 0 upto n inclusive.
- p95.2 (+0.155) [code] >>> is_prime(6) ⏎    ⟦ False⟧
- p95.5 (+0.172) [code] True ⏎ ⟦   ⟧ >>> below_threshold([1, 20, 4, 10], 5)

## prose punctuation or possessive (3)

In prose, the marked token is punctuation or a possessive/contraction apostrophe, or a closing parenthesis, right after a name or word (Jellicoe's, doesn't, Bryant ')').

- p98.1 (+0.459) [prose] The High Seas Fleet managed to punch through the British light forces without drawing the attention of Jellicoe⟦ '⟧s battleships , and subsequently reached Horns Reef by 04 : 00 on 1 June .
- p97.0 (+0.281) [prose] aying in his 14th and final NBA All @-@ Star Game in 2003 , Jordan passed Kareem Abdul @-@ Jabbar as the all @-@ time leading scorer in All @-@ Star Game history ( a record since broken by Kobe Bryant⟦ )⟧ .
- p99.1 (+1.185) [prose] He has expressed that he has no taste for shred guitar , saying that " Musically it doesn⟦ '⟧t do anything for me " and that he only solos when he thinks that he can within the context of the song .

## code table row comparison (3)

In a grade table written as code, the marked token is the comparison sign or the padding spaces before it (> 3.0 B+, > 2.7 B). The model predicts the next GPA threshold or grade.

- p97.3 (+0.317) [code] > 3.0                B+ ⏎            ⟦ >⟧ 2.7                B
- p96.2 (+0.218) [code] > 0.7                D  ⏎ ⟦           ⟧ > 0.0                D-
- p98.0 (+0.432) [code] > 3.3                A-  ⏎            ⟦ >⟧ 3.0                B+

## prose symbol or garbled character (2)

In prose, the marked token is a Greek letter, a special symbol, or a corrupted non-Latin character that does not form a normal word.

- p98.5 (+0.584) [prose] The first is a bicyclic oxathiane that has been employed in the synthesis of the⟦ β⟧ @-@ adrenergic compound dichloroisoproterenol ( DCI ) but is limited by the availability of only one enantiomer of the reagent .
- p97.8 (+0.397) [prose] The opening theme , " Akari ( Light ) -Tomoshibi- " (⟦ �⟧�� @-@ TOMOSHIBI- ) , was sung by Japanese singer Faylan .
