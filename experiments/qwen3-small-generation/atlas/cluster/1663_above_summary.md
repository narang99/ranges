# Neuron 1663, above tail: blind grouping by one Haiku judge

200 random tail tokens; 0 left unplaced, 0 placed twice.

| group | n | percentile median [p10, p90] | code | learned p99.1 (p98.5-99.7) |
| --- | ---: | --- | ---: | ---: |
| word fragment (split word piece) | 31 | p99.5 [p96.5, p99.7] | 0 | 21 |
| sentence-opening word | 23 | p99.0 [p99.0, p99.0] | 0 | 21 |
| auxiliary, modal, or to before a verb or predicate | 20 | p97.5 [p95.9, p98.7] | 0 | 4 |
| adjective or quantifier before a noun | 20 | p96.8 [p95.2, p98.2] | 0 | 1 |
| determiner or article before a noun | 18 | p96.6 [p95.2, p97.9] | 0 | 0 |
| preposition or conjunction starting a phrase | 18 | p97.2 [p95.3, p99.0] | 0 | 4 |
| code identifier or docstring wording | 15 | p98.3 [p96.1, p99.5] | 15 | 7 |
| code whitespace or indent token | 12 | p98.9 [p96.5, p99.5] | 12 | 7 |
| code statement keyword after indent | 11 | p99.5 [p98.2, p99.5] | 11 | 7 |
| code operator, comma, or bracket | 9 | p98.8 [p97.3, p99.1] | 9 | 5 |
| noun completing a fixed phrase | 9 | p96.3 [p95.6, p98.7] | 0 | 3 |
| punctuation or dash | 6 | p97.4 [p95.8, p99.1] | 0 | 2 |
| word before a name or title | 4 | p96.4 [p95.8, p98.5] | 0 | 1 |
| other | 4 | p97.0 [p96.2, p98.5] | 0 | 1 |
| all | 200 | | 47 | 84 |

## word fragment (split word piece) (31)

The marked token is a non-initial or initial piece of a word or name that the tokenizer split, such as Ele|phanta, Astr|onomical, or fl|otilla. Predicts the rest of the same word.

- p99.5 (+2.020) [prose] Then Defence Minister George⟦ Fern⟧andes confirmed the project in 1998 .
- p99.0 (+1.271) [prose] ⟦ Ele⟧phanta Island , or Gharapuri , is about 11 km ( 6 @.@ 8 mi ) east of the Apollo Bunder ( Bunder in Marathi means a " pier for embarkation and disembarkation of passengers and goods " ) on the Mumbai H
- p100.0 (+39.375) [prose] In the empire 's complex mix of religious traditions ,⟦ Th⟧oth was transmuted into the legendary esoteric teacher Hermes Trismegistus , and Isis , who was venerated from Britain to Mesopotamia , became the focus of a Greek @-@ style mystery cult .

## sentence-opening word (23)

The marked token is the first word of a capitalized sentence, such as In, On, At, She, The, or Following. Predicts a noun phrase, date, or clause that continues the new sentence.

- p99.0 (+1.287) [prose] ⟦ On⟧ 30 November 1943 , Eaton returned to the Northern Territory to establish No.
- p97.4 (+0.705) [prose] carbonaria , is distinguished microscopically by its spores that contain two oil droplets .⟦ Other⟧ genera with similar species with which G.
- p99.0 (+1.297) [prose] ⟦ Most⟧ of the equipment , arms , and machinery at the Little Rock Arsenal was removed to east of the Mississippi River by order of Maj.

## auxiliary, modal, or to before a verb or predicate (20)

The marked token is a verb slot: an auxiliary (was, were, is, had, has, have), a modal, or 'to' before an infinitive, or a verb right after its subject. Predicts a past participle, a predicate, or a verb phrase.

- p98.1 (+0.822) [prose] ps parted with protruding teeth ; statues adorned with a single bead necklace , earrings , plain twisted armlets and thick wristlets ; a stooped right shoulder ; a globe held at navel level ; the robe⟦ is⟧ held at the right thigh by
- p96.8 (+0.654) [prose] The Austro @-@ Hungarian ships⟦ were⟧ then recalled before seeing action .
- p97.4 (+0.712) [prose] The fleet rendezvoused with the British light cruiser Cardiff , which led the ships to the Allied fleet that was⟦ to⟧ escort the Germans to Scapa Flow .

## adjective or quantifier before a noun (20)

The marked token is an adjective, participle, or quantifier (both, more, many, minimal, total, new, first, British) that modifies a following noun. Predicts the head noun next.

- p95.2 (+0.546) [prose] The use of chiral sulfides in a stoichiometric fashion has proved⟦ more⟧ successful than the corresponding catalytic variants , but the substrate scope is still limited in all cases .
- p97.8 (+0.758) [prose] The bill passed easily , and met only⟦ minimal⟧ opposition in the Senate , becoming law on March 3 , 1849 .
- p97.5 (+0.724) [prose] At 17 : 30 , König 's crew spotted⟦ both⟧ the I Scouting Group and the 1st Battlecruiser Squadron approaching .

## determiner or article before a noun (18)

The marked token is a determiner (the, a, this, its, all) or an appositive article that starts a noun phrase. Predicts a noun or adjective-noun phrase next.

- p96.9 (+0.659) [prose] In⟦ the⟧ Treaty of Saint @-@ Germain @-@ en @-@ Laye , the transfer was not recognized ; instead , Zrínyi was given to Italy and broken up for scrap .
- p96.6 (+0.632) [prose] Elephanta caves are a network of sculpted caves located on Elephanta Island , or Gharapuri ( literally " the city of caves " ) in Mumbai Harbour , 10 kilometres ( 6 @.@ 2 mi ) to the east of⟦ the⟧ city of Mumbai in the Indian state of Maharashtra .
- p95.8 (+0.578) [prose] His name figures prominently in the Northern Territory , commemorated by Lake Eaton in Central Australia , Eaton Place in⟦ the⟧ Darwin suburb of Karama , Charles Eaton Drive on the approach to Darwin International Airport , and the Charles Moth Eaton Saloon Bar in the Tennant Creek Goldfields Hotel .

## preposition or conjunction starting a phrase (18)

The marked token is a preposition (of, on, in, to, from, during, by, as, at) or a clause word (if, which, but, not) after a noun or verb. Predicts a noun phrase, a time or place, or a clause.

- p99.5 (+2.270) [prose] In October 2006 , the pilot aired on NBC⟦ as⟧ 30 Rock .
- p98.2 (+0.849) [prose] e downgrading of Mexican international credit and a general economic crisis as a result of ongoing social unrest , as well as that of the large landowners who were willing to come to terms with Madero⟦ if⟧ it would put an end to the agrarian uprisings .
- p95.3 (+0.552) [prose] They compiled reports⟦ on⟧ looted and destroyed works and provided artists and scholars with means to continue their work and their publications and to support their families .

## code identifier or docstring wording (15)

The marked token is a name piece inside a function or variable, or a word in a docstring or doctest example, such as _pal in is_palindrome or the verb in a function description. Predicts the continuation of a code name or a docstring phrase.

- p99.5 (+3.727) [code] return string ⏎     if is⟦_pal⟧indrome(string):
- p95.3 (+0.552) [code] """ ⏎     "Given an array representing a branch of a tree⟦ that⟧ has non-negative integer nodes
- p98.2 (+0.834) [code] encrypt('asdfghjkl') returns 'ewhjklnop' ⏎     encrypt('gf')⟦ returns⟧ 'kj'

## code whitespace or indent token (12)

The marked token is a space, indent, or newline-adjacent blank inside a code line or docstring example, such as the spacing before a returned value or the indent before a new statement. Predicts the next code token (a keyword, a number, or a string).

- p99.4 (+1.990) [code] binary = binary + bin(decimal)[2:] ⏎ ⟦   ⟧ binary = binary + "db"
- p95.6 (+0.567) [code] >>> change_base(7, 2) ⏎ ⟦   ⟧ '111'
- p96.6 (+0.635) [code] digitSum("abcCd") => 67 ⏎         digitSum("helloE") =>⟦ ⟧69

## code statement keyword after indent (11)

The marked token is the first keyword of a statement at the start of an indented line (return, if, while, raise, from). Predicts the rest of the statement, often a boolean value or a condition.

- p99.5 (+3.076) [code] suffix = string[-1:] ⏎    ⟦ while⟧ not is_palindrome(suffix):
- p99.5 (+2.350) [code] if a == 0: ⏎        ⟦ return⟧ True
- p99.5 (+3.344) [code] if n % i == 0: ⏎            ⟦ return⟧ False

## code operator, comma, or bracket (9)

The marked token is punctuation or an operator inside an expression, call, list, or comparison, such as a comma between arguments, a plus in an index, or an opening bracket. Predicts the next operand or argument.

- p97.8 (+0.757) [code] [1, 2, 3] ⏎     >>> sort_even([5, 6⟦,⟧ 3, 4])
- p97.4 (+0.708) [code] return False ⏎     for i in range(2⟦,⟧ n):
- p98.4 (+0.906) [code] for i in range(len(s) - 2): ⏎         if s[i] == s[i + 1] or s[i] == s[i⟦ +⟧ 2] or s[i + 1] == s[i + 2]:

## noun completing a fixed phrase (9)

The marked token is the final noun of a fixed name or compound, such as Royal Air Force, High Seas Fleet, Bay of Bengal, or naval defenses. Predicts a preposition, punctuation, or the end of the phrase.

- p95.4 (+0.557) [prose] For the ironclad present at the Battle of Lissa of the same⟦ name⟧ , see SMS Erzherzog Ferdinand Max ( 1865 ) .
- p98.8 (+1.117) [prose] w inches long on the left side of her chin and cheek , the cause of which remained unexplained to the public until a 2008 Vanity Fair profile by Maureen Dowd , and subsequently in her autobiographical⟦ book⟧ , where she revealed that " during the spring semester of kindergarten , I was slashed in the face by a stranger in the alley behind my house " .
- p98.6 (+0.984) [prose] Piloting his own light plane , he was greeted by four Wirraways that proceeded to escort him into⟦ landing⟧ ; the Minister subsequently complimented Eaton on the " keen @-@ ness and efficiency of all ranks " , particularly considering the challenging environment .

## punctuation or dash (6)

The marked token is a comma, period, dash, quote, or hyphen-like @-@ token in prose. Predicts the start of the next clause or item.

- p96.9 (+0.661) [prose] Following the release of the record , Townsend and several other musician friends he knew in Vancouver recorded his first solo album in 1996 entitled Punky Brüster⟦ –⟧ Cooked on Phonics .
- p96.2 (+0.608) [prose] On the 34th season premiere episode , aired September 13 , 2008 , Fey imitated Palin in a sketch , alongside Amy Poehler as Hillary Clinton⟦ .⟧ Their repartee included Clinton needling Palin about her " Tina Fey glasses " .
- p98.6 (+0.980) [prose] Kriegsmarine )⟦ ,⟧ named for the Zrinski , a noble Croatian family .

## word before a name or title (4)

The marked token is a word right before the name or title it introduces, such as film before a film title, a rank before a surname, or a first name. Predicts a proper name next.

- p96.6 (+0.634) [prose] A Christmas ballad , the song was inspired by a scene in the holiday feature⟦ film⟧ Love Actually ( 2003 ) , in which someone confesses unrequited love towards another .
- p99.3 (+1.795) [prose] With the prospect of another rebuild looming the Blue Jackets ' captain and best player ,⟦ Rick⟧ Nash , requested to be traded , though he would remain with the team for the entire season .
- p96.3 (+0.610) [prose] In 1940 , the⟦ Barker⟧ 's live @-@ in maid retired , and Dorothy Barker closed her school at the back of the house in The Waldrons .

## other (4)

Items that fit none of the groups above, such as a possessive 's before a name, a noun inside an idiom like in being or in honor, or a parenthesis-opened label.

- p97.5 (+0.721) [prose] Since coal was diverted to the newer Tegetthoff @-@ class battleships , the remainder of the war saw Zrínyi and the rest of the Austro @-@ Hungarian Navy acting as a fleet in⟦ being⟧ .
- p96.1 (+0.598) [prose] Markgraf was named in⟦ honor⟧ of the royal family of Baden .
- p99.0 (+1.245) [prose] According to literary scholar Richard Patterson , " Vargas Llosa '⟦s⟧ expands all the way into the very " dark area " of Trujillo 's consciousness ( as the storyteller dares to conceive it ) .

## Confounder: window starts

- 24 of the 200 samples are position 0 of a WikiText window (20 of the 23 "sentence-opening word" items). There the neuron reads a fixed +1.25 to +1.31 (about p99.0) with no context.
- These are not a pattern of the neuron's tail. `cluster_inputs.py` now skips position 0; this sample was drawn before that fix.
