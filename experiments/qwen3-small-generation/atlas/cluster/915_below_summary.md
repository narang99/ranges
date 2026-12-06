# Neuron 915, below tail: blind grouping by one Haiku judge

200 random tail tokens; 0 left unplaced, 0 placed twice.

| group | n | percentile median [p10, p90] | code | p5/p95 model p2.5 (p2.0-3.0) |
| --- | ---: | --- | ---: | ---: |
| prose function word or auxiliary verb | 56 | p1.8 [p0.6, p4.3] | 0 | 9 |
| other | 29 | p2.7 [p1.1, p4.3] | 0 | 5 |
| code line-break or indent token | 20 | p1.2 [p0.7, p3.0] | 20 | 3 |
| prose word fragment | 20 | p0.7 [p0.4, p2.1] | 0 | 1 |
| code docstring or example literal word | 19 | p0.8 [p0.4, p3.1] | 19 | 1 |
| prose capitalized title or name word | 17 | p1.7 [p0.5, p4.3] | 0 | 1 |
| code parameter, argument, or call punctuation | 14 | p1.0 [p0.7, p3.0] | 14 | 1 |
| prose hyphen, at-sign, or number piece | 9 | p1.6 [p0.9, p3.1] | 0 | 2 |
| code statement keyword or identifier at line start | 8 | p1.1 [p0.4, p1.7] | 8 | 0 |
| code operator in a test or assignment | 8 | p1.0 [p0.9, p4.1] | 8 | 0 |
| all | 200 | | 69 | 23 |

## prose function word or auxiliary verb (56)

The marked token is a determiner, preposition, conjunction, or auxiliary verb (the, a, an, was, were, been, of, to, and, For). The next token is a noun, adjective, or past participle that the grammar requires.

- p4.3 (-0.498) [prose] The film was a watershed for Bollywood 's scriptwriters ,⟦ who⟧ were not paid well before Sholay ; after the film 's success , script writing became a more respected profession .
- p1.4 (-0.974) [prose] This led to a⟦ so⟧ @-@ called " freeze @-@ out " on Jordan , where players refused to pass him the ball throughout the game .
- p3.4 (-0.547) [prose] This approach has⟦ been⟧ reported to work in reducing reports of anti @-@ social behaviour at times when FITs are deployed in specific neighbourhoods .

## other (29)

The marked token is a content noun, adjective, or punctuation mark whose next-token prediction does not share a clear surface rule with the other groups. Examples include nouns like verdict, space, court, and air, and tokens like a comma before a clause.

- p1.4 (-0.971) [prose] Egyptian texts often refer to deities ' true⟦ ,⟧ underlying forms as " mysterious " .
- p2.8 (-0.610) [prose] It became the highest grossing Bollywood film of 1975 , and film ranking website Box Office India has given the film a⟦ verdict⟧ of " All Time Blockbuster " .
- p3.1 (-0.579) [prose] schools , police inspections of student belongings , mass arrests of students and teachers , and the use of students as⟦ forced⟧ laborers , often by transporting them to Germany as seasonal workers .

## code line-break or indent token (20)

The marked token is a newline or a run of indentation spaces at the start of a new code line, docstring line, or example, usually after a return, a closing docstring, or a complete statement. The next token starts a new statement, example, or blank line.

- p0.4 (-8.180) [code] Given a positive integer n, return the count of the numbers of n-digit ⏎ ⟦   ⟧ positive integers that start or end with 1.
- p1.7 (-0.826) [code] """ ⏎     You'll be given a string of words, and your task is to count the number⟦ ⏎ ⟧    of boredoms. A boredom is a sentence that starts with the word "I".
- p2.9 (-0.600) [code] return True ⏎ ⟦   ⟧ if q == [40]:

## prose word fragment (20)

The marked token is the first or middle piece of a word or name that the tokenizer split, such as Tor, Cass, fal, gen, or ismo. The next token completes the same word.

- p1.0 (-1.379) [prose] The Gregorian Tower ( Italian : Torre Gregoriana ) or Tower of the Winds ( Italian :⟦ Tor⟧re dei Venti ) is a round tower located above the Gallery of Maps , which connects the Villa Belvedere with the Apostolic Palace in Vatican City .
- p1.1 (-1.226) [prose] Tr⟦uj⟧illo is tormented by incontinence and impotence ; and this storyline intersects with Urania 's narrative when it is revealed that Urania was sexually assaulted by Trujillo .
- p0.8 (-1.732) [prose] He was a member of the Tar⟦ He⟧els ' national championship team in 1982 .

## code docstring or example literal word (19)

The marked token is a digit, quote, or ordinary word inside a docstring phrase, a string literal, or an example value or output. Examples include the digit 1 in 10, a closing quote in a string, or words like of, and, distinct, or more in a task description.

- p3.2 (-0.565) [code] True ⏎     >>> monotonic([1, 20, 4, ⟦1⟧0])
- p3.0 (-0.585) [code] For num = "123456789ABCDEF0" the output should be 6. ⏎     For num = "2020⟦"⟧ the output should be 2.
- p0.8 (-1.875) [code] def remove_duplicates(numbers: List[int]) -> List[int]: ⏎     """ From a list of integers, remove all elements that occur⟦ more⟧ than once.

## prose capitalized title or name word (17)

The marked token is a capitalized word inside a multi-word proper name, award, title, or organization (Finals, Blue, Supreme, Olympic, Washington). The next token continues the name.

- p1.4 (-0.941) [prose] Jordan 's individual accolades and accomplishments include five Most Valuable Player ( MVP ) Awards , ten All @-@ NBA⟦ First⟧ Team designations , nine All @-@ Defensive First Team honors , fourteen NBA All @-@ Star Game appearances , three All @-@ Star Game MVP Awards , ten scoring titles , three steals titles , six NBA Fin
- p4.3 (-0.496) [prose] PTV was established by several ex @-@ executives of the Thai Rak⟦ Thai⟧ party .
- p0.5 (-4.297) [prose] The Bulls won their third⟦ NBA⟧ championship on a game @-@ winning shot by John Paxson and a last @-@ second block by Horace Grant , but Jordan was once again Chicago 's leader .

## code parameter, argument, or call punctuation (14)

The marked token is a comma, colon, bracket, or identifier inside a function signature, call, or type annotation, such as after a parameter name or before a type. The next token is the next parameter, type, or argument.

- p3.4 (-0.549) [code] """ ⏎     return [len⟦(paren⟧_string.split('()')) for paren_string in paren_string.split(' ')]
- p1.9 (-0.747) [code] greater than 1 that is not a product of two smaller natural numbers). ⏎     Hexadecimal digits are 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, A⟦,⟧ B, C, D, E, F.
- p0.8 (-1.694) [code] """ ⏎     return sum(1 for c in num⟦ if⟧ c in "2357BDF" and int(c) in [2, 3, 5, 7, 11, 13, 17])

## prose hyphen, at-sign, or number piece (9)

The marked token is a piece of a split number, hyphen, or @-@ or @.@ tokenization artifact (such as @.@, @-@, a digit of a year, or a digit of a count). The next token continues that number or compound.

- p3.4 (-0.547) [prose] In the 1992 – 93 season , despite a 32 @.@ 6 ppg , 6 @⟦.@⟧ 7 rpg and 5 @.@ 5 apg campaign , Jordan 's streak of consecutive MVP seasons ended as he lost the award to his friend Charles Barkley .
- p3.0 (-0.590) [prose] This species is a bottom @⟦-⟧@ dweller that prefers habitats with fine sediment .
- p1.6 (-0.853) [prose] The Pre⟦ @⟧-@ Raphaelites were a strong , lifelong influence on Barker .

## code statement keyword or identifier at line start (8)

The marked token is a keyword or identifier that begins a statement or instruction: return, raise, Write, or a variable like seen. The model predicts the rest of that statement or instruction.

- p1.3 (-1.056) [code] if x < base: ⏎        ⟦ return⟧ str(x)
- p1.0 (-1.377) [code] """Task ⏎    ⟦ Write⟧ a function that takes a string as input and returns the sum of the upper characters only'
- p1.6 (-0.829) [code] return (0, 1) ⏎    ⟦ return⟧ (sum(numbers), numbers[0] * sum_product(numbers[1:]))

## code operator in a test or assignment (8)

The marked token is an equality, assignment, or arithmetic operator (==, =, +) inside a condition or expression. The next token is the compared value or right-hand operand.

- p1.0 (-1.332) [code] return True ⏎     if q⟦ ==⟧ [9]:
- p1.4 (-0.937) [code] """ ⏎     balance⟦ =⟧ 0
- p1.0 (-1.420) [code] return True ⏎     if q⟦ ==⟧ [23]:
