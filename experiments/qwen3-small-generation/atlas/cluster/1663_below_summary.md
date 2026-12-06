# Neuron 1663, below tail: blind grouping by one Haiku judge

200 random tail tokens; 0 left unplaced, 0 placed twice.

| group | n | percentile median [p10, p90] | code | p5/p95 model p1.2 (p0.7-1.7) |
| --- | ---: | --- | ---: | ---: |
| word or name fragment | 76 | p2.1 [p0.8, p4.0] | 0 | 26 |
| digit or number format | 29 | p2.6 [p1.0, p4.8] | 2 | 7 |
| code operator or punctuation in an expression | 28 | p2.5 [p0.5, p4.2] | 28 | 5 |
| prose function word or whole word | 21 | p2.7 [p0.3, p4.4] | 0 | 3 |
| punctuation after a word in prose | 15 | p3.0 [p0.9, p4.3] | 0 | 2 |
| function signature or raise syntax | 12 | p0.5 [p0.4, p0.5] | 12 | 0 |
| docstring or comment wording | 10 | p1.5 [p0.5, p3.6] | 10 | 3 |
| code indentation or line start | 8 | p2.4 [p0.4, p3.9] | 8 | 2 |
| other | 1 | p3.3 [p3.3, p3.3] | 0 | 0 |
| all | 200 | | 60 | 48 |

## word or name fragment (76)

Prose only. The marked token is a piece of a word, a split proper name, or a title, and the next token continues that same word or name (e.g. "Tr|ujillo", "Z|rí|nyi", "reg|gaeton", "dest|it|ute", "Sche|er", "Mc|Blair"). Also covers the first word of a multi-word name, such as "West| End" or "Little| Rock". Predict the rest of the word or name.

- p3.0 (-0.963) [prose] Urania retells her father 's descent into political disgrace , and the betrayal that forms the crux of both Urania 's storyline and that of Tr⟦uj⟧illo himself .
- p1.0 (-1.476) [prose] SMS Zrínyi ( " His Majesty 's ship Z⟦rí⟧nyi " ) was a Radetzky @-@ class pre @-@ dreadnought battleship ( Schlachtschiff ) of the Austro @-@ Hungarian Navy ( K.u.K.
- p0.5 (-2.592) [prose] At the 2003 All @-@ Star Game , Jordan was offered a starting spot from Tracy⟦ McGr⟧ady and Allen Iverson , but refused both .

## digit or number format (29)

The marked token is a digit, a space before a digit, or a separator inside a number ("@,@", "@.@", " 000"). Covers years, measurements, scores, money, and code outputs such as "=> 67". The next token is a digit, a thousands group, or a decimal part.

- p2.4 (-1.059) [prose] In 2014 and 2015 , the Jewish Community of Zagreb presented new plans for a 10 @,@ 600 m2 ( 114 @,@⟦ ⟧000 sq ft ) multi @-@ purpose Jewish center and synagogue in Praška Street .
- p4.9 (-0.777) [prose] The planet and its star were presented along with WASP @-@ 45b and WASP @-@ 46b on May 17 ,⟦ ⟧2011 by a team of scientists testing the idea that Hot Jupiters tend to have circular orbits , an assumption that is made when the orbital eccentricity of such planets are not well @-@ constrained .
- p2.9 (-0.985) [code] digitSum("abAB") => 131 ⏎         digitSum("abcCd") =>⟦ ⟧67

## code operator or punctuation in an expression (28)

Code only. The marked token is an operator (+, ==, **, =>, +=), a comma, or a bracket inside an expression, call, argument list, or literal. Covers list entries and calls such as "[1, 3|,| 5]" and "q |==| [38]". The next token is an operand, a value, or the closing part of the expression.

- p0.2 (-20.703) [code] binary = "db" ⏎     binary = binary⟦ +⟧ bin(decimal)[2:]
- p3.5 (-0.893) [code] if a + b > c and a + c > b and b + c > a: ⏎         return (a * b * c) / (4 * math.sqrt(a ** 2 + b ** 2 - c⟦ **⟧ 2))
- p4.4 (-0.820) [code] sum to zero, and False otherwise. ⏎     >>> pairs_sum_to_zero([1, 3⟦,⟧ 5, 0])

## prose function word or whole word (21)

Prose only. The marked token is a whole common word or a function word (of, the, in, with, is, a, to, time, percentage, economic) that follows a noun, verb, or preposition. The model predicts the next common word or phrase, usually a noun phrase or a continuation of the same sentence.

- p0.9 (-1.563) [prose] Along with her three sister ships , König , Grosser Kurfürst , and Kronprinz , Markgraf took part in most of the fleet actions during the war , including⟦ the⟧ Battle of Jutland on 31 May and 1 June 1916 .
- p4.3 (-0.826) [prose] As a freshman in coach Dean Smith 's team @-@ oriented system , he was named ACC Freshman of the Year after he averaged 13 @.@ 4 points per game ( ppg ) on 53 @.@ 4 % shooting ( field goal⟦ percentage⟧ ) .
- p0.2 (-20.094) [prose] Townsend worked on the band 's first album , Accelerated Evolution , at the same⟦ time⟧ he was working on Strapping Young Lad , spending half the week on one and half on the other .

## punctuation after a word in prose (15)

Prose only. The marked token is an apostrophe, comma, hyphen, or period that follows a word. Covers possessive or contraction "'" ("it| 's", "gods| '"), a list comma, a hyphen in a compound ("co| @-@"), and a sentence-end period. The model predicts "s", a continuation of the list, or the next word of the sentence.

- p4.3 (-0.825) [prose] Hey , can we make this more bluesy⟦ .⟧ And he just , like Harry Potter , made this happen .
- p1.1 (-1.409) [prose] She further added , " The thing about Christmas is that it almost doesn 't matter what mood you 're in or what kind of a year you 've had — it⟦ '⟧s a fresh start .
- p3.0 (-0.971) [prose] Unwilling to spend so much time away from his family , he left the Lightning in 1999 and settled in the Atlanta area , joining his brother⟦ '⟧s car dealership in Jonesboro , Georgia .

## function signature or raise syntax (12)

Code only. The marked token is the colon, arrow, or type after a parameter ("n:| int", "->| List", "operations|:"), a function name or parameter name inside a def line, or the exception name after "raise". The model predicts a type, a return type, or the rest of the signature.

- p0.5 (-2.197) [code] def fib(n:⟦ int⟧):
- p0.5 (-2.148) [code] if xs[8] > 0: ⏎         raise⟦ ValueError⟧("xs must have largest non zero coefficient")
- p0.4 (-5.766) [code] def sum_product(numbers: List[int])⟦ ->⟧ Tuple[int, int]:

## docstring or comment wording (10)

Code only, inside a docstring or comment. The marked token is an English word, function word, or placeholder phrase ("# Your| code", "should| be", "at| the", "strange| order"). The model predicts the next word of the instruction text, not code syntax.

- p1.3 (-1.332) [code] """ ⏎     # Your⟦ code⟧ here
- p1.6 (-1.245) [code] """ ⏎     Check if⟦ two⟧ words have the same characters.
- p0.5 (-2.736) [code] ''' ⏎     Write a function that accepts two lists of⟦ strings⟧ and returns the list that has

## code indentation or line start (8)

Code only. The marked token is leading whitespace or the first token of a line, such as the indent before "return" or ">>>", a doctest prompt, or the opening of a list element. The model predicts the next statement, prompt, or element.

- p3.2 (-0.939) [code] [2, 2, 2] ⏎    ⟦ >>>⟧ factorize(25)
- p3.4 (-0.909) [code] if len(string) == 1: ⏎ ⟦       ⟧ return False
- p4.4 (-0.820) [code] False ⏎    ⟦ >>>⟧ pairs_sum_to_zero([1, 3, -2, 1])

## other (1)

Garbled or mixed-encoding text (replacement characters and Japanese script) that does not fit a clear rule.

- p3.3 (-0.931) [prose] Senjō no Valkyria 3 : Unrecorded Chronicles ( Japanese :⟦ �⟧�場のヴァルキュリア3 , lit .
