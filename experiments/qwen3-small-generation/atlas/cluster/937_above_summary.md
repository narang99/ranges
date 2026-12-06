# Neuron 937, above tail: blind grouping by one Haiku judge

200 random tail tokens; 0 left unplaced, 0 placed twice.

| group | n | percentile median [p10, p90] | code | none (no model is high) |
| --- | ---: | --- | ---: | ---: |
| common word completing a phrase in prose | 70 | p96.9 [p95.5, p98.4] | 5 | 0 |
| word fragment of a split word or name | 33 | p97.5 [p95.3, p99.6] | 2 | 0 |
| code operator, bracket, or punctuation | 25 | p99.1 [p96.5, p99.5] | 25 | 0 |
| function word inside a sentence | 20 | p96.7 [p95.3, p98.2] | 0 | 0 |
| number or digit in a value, index, or constant | 19 | p99.1 [p96.7, p99.5] | 17 | 0 |
| code name: variable, function, module, or keyword-adjacent identifier | 12 | p99.2 [p96.0, p99.5] | 12 | 0 |
| punctuation or quote mark in prose | 11 | p97.5 [p95.5, p99.4] | 0 | 0 |
| proper noun or named entity | 10 | p96.7 [p95.4, p98.1] | 0 | 0 |
| all | 200 | | 61 | 0 |

## common word completing a phrase in prose (70)

The marked token is an ordinary content word (a noun, adjective, verb, or adverb such as game, season, species, award, resignation, element, past, or a unit like 'in') that ends or modifies a noun phrase after 'the', 'a', or a possessive. The model is predicting the head noun or the continuation of the phrase, with no special token shape. Docstring words such as 'them', 'value', 'level', and 'Return' fall here too.

- p95.4 (+0.292) [prose] When play resumed , Jordan received the⟦ inbound⟧ pass , drove to the basket , and hit a shot over several Jazz defenders , cutting the Utah lead to 86 – 85 .
- p96.5 (+0.365) [prose] After recording and touring with Vai , Townsend was discouraged by what he found in the⟦ music⟧ industry , and vented his anger on the solo album Heavy as a Really Heavy Thing released under the pseudonym Strapping Young Lad .
- p98.0 (+0.545) [prose] The public⟦ destruction⟧ of Polish books was not limited to those seized from libraries , but also included those books that were confiscated from private homes .

## word fragment of a split word or name (33)

The marked token is a piece of a longer word, name, or identifier that the tokenizer split, such as the first or middle part of Kookabur|ra, Abdoulai| Dem|ba, prime|_f|ib, or the start of a word like inhab|iting. The model is completing a word it has already started, not choosing a new word.

- p95.1 (+0.279) [prose] After winning the Na⟦ism⟧ith and the Wooden College Player of the Year awards in 1984 , Jordan left North Carolina one year before his scheduled graduation to enter the 1984 NBA draft .
- p99.5 (+1.759) [prose] On the first day of the following season , Stansfield was substituted through injury after 16 minutes of an eventual 2 – 2 home draw with Gravesend & Northfleet to be replaced by Abdoulai⟦ Dem⟧ba .
- p96.7 (+0.384) [prose] rday Night Live ( 1998 @-@ 2006 ) , for her impression of former Alaska Governor and 2008 Vice @-@ Presidential candidate Sarah Palin , and for creating acclaimed series 30 Rock ( 2006 – 2013 ) and Un⟦break⟧able Kimmy Schmidt ( 2015 – present ) .

## code operator, bracket, or punctuation (25)

The marked token is an operator (=, ==, %, +, ^, >, <), a closing or opening bracket or paren, or a colon or comma in Python code or code docstrings. The model is predicting the code's next syntactic symbol or the operand after it.

- p96.3 (+0.350) [code] """ ⏎     return ''.join([str(int(a[i])⟦ ^⟧ int(b[i])) for i in range(len(a))])
- p99.5 (+2.236) [code] alphabet = alphabet[2:] + alphabet[:2] ⏎     encrypted⟦ =⟧ ''
- p99.5 (+2.703) [code] for i in range(len(l)): ⏎         for j in range(i+1, len(l⟦)): ⏎ ⟧            for k in range(j+1, len(l)):

## function word inside a sentence (20)

The marked token is a grammatical function word such as the, of, to, is, was, his, her, their, who, it, can, would, or a pronoun or auxiliary. The model is predicting the grammatical slot that follows, often a noun phrase or verb.

- p96.5 (+0.366) [prose] In the deal , Columbus acquired defenseman Jack Johnson and a first @-@ round draft pick ; the team was given the choice⟦ of⟧ taking the pick in either 2012 or 2013 .
- p96.1 (+0.335) [prose] Not all of these people are suspects in crime however , people⟦ can⟧ be filmed if they are thought to associate with prolific offenders or if they have been stopped in an area of high crime under suspicious circumstances .
- p95.3 (+0.288) [prose] Earl Van Dorn in April and May 1862 , and accountability for it⟦ is⟧ lost at that point .

## number or digit in a value, index, or constant (19)

The marked token is a digit, a number, or the slot right before one, inside code (indices like xs[3], constants like 10000, arguments like modp(3, 5), return values) or in prose numbers (e.g. '4 Carats'). The model is predicting a numeric value or index.

- p99.2 (+1.012) [prose] For addition of sulfur ylides to enones , higher⟦ ⟧1 @,@ 4 @-@ selectivity is typically obtained with sulfoxonium reagents than with sulfonium reagents .
- p98.1 (+0.563) [prose] " Clarkson and Kurstin co @-@ wrote " ⟦4⟧ Carats " with Cathy Dennis and Livvi Franc .
- p98.4 (+0.664) [code] raise ValueError("xs must have largest non zero coefficient") ⏎     if xs[1] < ⟦0⟧:

## code name: variable, function, module, or keyword-adjacent identifier (12)

The marked token is a Python identifier (a variable such as l, q, n, i, text, fruits, or a function or method such as .startswith, sum, str) or a module name after 'from ... import', or an 'elif'/'for' keyword token at a line start. The model is predicting which name or keyword comes next in the code.

- p95.9 (+0.322) [code] """ ⏎     return [s for s in strings if s⟦.startswith⟧(prefix)]
- p97.6 (+0.473) [code] from⟦ typing⟧ import List
- p95.7 (+0.309) [code] 15 ⏎     >>>⟦ sum⟧_to_n(10)

## punctuation or quote mark in prose (11)

The marked token is a comma, period, apostrophe, quotation mark, parenthesis, or hyphen inside an English sentence (e.g. the comma after a clause, a closing quote after a title, a hyphen in a number range like 1 @,@ 6 @-@ 2). The model is predicting how the clause or quote ends.

- p99.0 (+0.742) [prose] Markgraf displaced 25 @,@ 796 t ( 25 @,@ 389 long tons ) as built and 28 @,@ 600 t ( 28 @,@ 100 long tons ) fully loaded , with a length of 175 @.@ 4 m ( 575 ft 6 in )⟦ ,⟧ a beam of 19 @.@ 5 m ( 64 ft 0 in ) and a draft of 9 @.@ 19 m ( 30 ft 2 in ) .
- p95.5 (+0.298) [prose] The Blue Jackets⟦ '⟧ record of 29 – 46 – 7 [ note 1 ] was the worst record in the NHL for 2011 – 12 and the first time in franchise history they finished in last place .
- p97.1 (+0.418) [prose] Strengthened by the addition of rebound specialist Dennis Rodman , the Bulls dominated the league⟦ ,⟧ starting the season 41 – 3 , and eventually finishing with the then @-@ best regular season record in NBA history ( later surpassed by the 2015 – 16 Golden State Warriors ) : 72 – 10 .

## proper noun or named entity (10)

The marked token is a capitalized name of a team, place, organization, show, event, or nationality (e.g. Bulls, Dominican, Democrats, NBC, Navy, Team, Sisters, American, Game in 'All-Star Game'). The model is predicting the rest of a known named entity or a name that follows an earlier mention.

- p96.3 (+0.349) [prose] The most apparent confrontation of memory is on the part of Urania Cabral , who has returned to the⟦ Dominican⟧ Republic for the first time in 30 years , and is forced to confront her father and the traumas that led her to leave the country at 14 .
- p97.8 (+0.521) [prose] During the 1997 NBA All @-@ Star⟦ Game⟧ , Jordan posted the first triple double in All @-
- p95.6 (+0.304) [prose] In the playoffs , the⟦ Bulls⟧ lost only three games in four series ( Miami Heat 3 @-@ 0 , New York Knicks 4 @-@ 1 , Orlando Magic 4 @-@ 0 ) .
