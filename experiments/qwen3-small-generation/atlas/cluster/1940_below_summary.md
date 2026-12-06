# Neuron 1940, below tail: blind grouping by one Haiku judge

200 random tail tokens; 0 left unplaced, 0 placed twice.

| group | n | percentile median [p10, p90] | code | intact p3.5 (p2.5-4.5) | learned p1.0 (p0.5-1.5) |
| --- | ---: | --- | ---: | ---: | ---: |
| Name piece | 47 | p1.5 [p0.4, p4.0] | 0 | 16 | 12 |
| Common word piece | 23 | p2.0 [p0.4, p4.6] | 0 | 5 | 2 |
| Code docstring, doctest, or import | 20 | p1.7 [p0.5, p3.7] | 20 | 6 | 3 |
| Clause subject or auxiliary verb | 19 | p3.6 [p1.4, p4.6] | 0 | 10 | 3 |
| Article or preposition, or noun after one | 19 | p2.5 [p1.5, p4.4] | 0 | 8 | 3 |
| Start of a proper name or abbreviation | 18 | p1.8 [p0.5, p4.4] | 0 | 4 | 4 |
| Modifier, relative word, or participle | 15 | p3.1 [p1.2, p4.4] | 0 | 10 | 3 |
| Code def signature | 12 | p2.7 [p0.5, p4.3] | 12 | 6 | 1 |
| Symbol inside a number or @-@ compound | 9 | p3.9 [p2.5, p4.8] | 0 | 5 | 0 |
| Number or unit after a quantity | 9 | p2.2 [p1.4, p4.5] | 0 | 4 | 2 |
| Punctuation, apostrophe, or conjunction in prose | 8 | p3.7 [p2.1, p4.4] | 0 | 6 | 1 |
| other | 1 | p0.4 [p0.4, p0.4] | 1 | 0 | 0 |
| all | 200 | | 33 | 80 | 34 |

## Name piece (47)

A capitalized name, title, place, or Latinized term split across tokens, where the marked token is the first or middle piece and the next token completes the name (e.g. 'V' in Vargas, 'Ch' in Chervona, 'Mol' in Molina, 'WAS' in WASP). Also covers a single initial or first piece before a name continues.

- p0.9 (-0.893) [prose] Kennedy , and Cuba under Castro .⟦ V⟧argas Llosa also speculates upon Trujillo 's innermost thoughts and paints a picture of a man whose physical body is failing him .
- p1.5 (-0.531) [prose] Although the Kyodo News Agency noted speculation that Saprang would stage a coup against Anupong ,⟦ S⟧aprang denied coup rumors , saying that another coup would be " suicide .
- p1.3 (-0.613) [prose] Krasnyi Kavkaz , in company with the cruisers⟦ Ch⟧ervona Ukraina , Komintern and a number of destroyers , laid down a defensive mine barrage protecting the Black Sea Fleet base at Sevastopol on 22 June .

## Common word piece (23)

A lowercase or ordinary word split across tokens, where the marked token is a fragment (e.g. 'agr' in agrarian, 'per' in perished, 'fruit' plus 'b' in bodies, 'pre-dread' plus 'n' in dreadnought). The next token finishes the word, so the model is mid-spelling.

- p5.0 (-0.182) [prose] Because of the close connection between these goddesses , they could both wear the cow @-@ horn⟦ he⟧address that was originally Hathor 's alone .
- p4.5 (-0.199) [prose] that the⟦ counter⟧feiting allegations were greatly exaggerated .
- p0.4 (-6.594) [prose] Since no⟦ ins⟧criptions on any of the island have been discovered , the ancient history of the island is conjectural , at best .

## Code docstring, doctest, or import (20)

A token inside a docstring, doctest example (>>> lines), or import line of a code block (e.g. 'abc' in a filter_by_prefix call, '("' in remove_vowels, 'typing' in from typing import List). The next token is code or a docstring phrase.

- p0.8 (-1.014) [code] digitSum("woArBld") => 131 ⏎         digitSum("a⟦A⟧aaaXa") => 153
- p0.5 (-5.617) [code] anti_shuffle('hello') returns 'ehllo' ⏎     anti_shuffle('Hello World!!!') returns 'Hello !!!⟦W⟧dlor'
- p1.0 (-0.767) [code] it returns True if there are three distinct elements in the list that ⏎     sum to zero⟦,⟧ and False otherwise.

## Clause subject or auxiliary verb (19)

A clause subject (a noun, 'The novel', 'She', 'They', 'He') or an auxiliary such as was, were, had, is, have right after a subject, where a past participle or adverb is predicted next (e.g. 'was' in 'was formally commissioned', 'were' in 'were interned').

- p2.2 (-0.402) [prose] In January 1990 , two police cruisers⟦ were⟧ severely damaged during a chase on Route 4 .
- p1.6 (-0.513) [prose] 79 Wing at Batchelor , Northern Territory , in 1943 , and⟦ was⟧ mentioned in despatches during operations in the South West Pacific .
- p2.7 (-0.335) [prose] The garrison at Fort Smith⟦ had⟧ been previously transferred to the United States Arsenal in this city ( Little Rock ) .

## Article or preposition, or noun after one (19)

A determiner or preposition ('the', 'of', 'in', 'an', 'as') before a noun phrase, or the noun directly after such a word or 'and' (e.g. 'the atmosphere', 'of protests', 'in gathering', 'the years', 'for melting'). The model expects a noun phrase.

- p1.5 (-0.536) [prose] The report also noted that most of the people on " spotter cards " , used by the police photographers , were those involved in the organisation of⟦ protests⟧ and that FITs also attend meetings where demonstrations are organised .
- p4.9 (-0.185) [prose] The same trough that pushed the storm across Florida had moved to the north , allowing for high pressure to develop in the upper levels of⟦ the⟧ atmosphere .
- p2.6 (-0.350) [prose] companies avoiding tax , despite Commander Bob Broadhurst telling a parliamentary committee in May 2009 , that only uniformed officers distinguishable by their blue and yellow jackets were involved in⟦ gathering⟧ intelligence at protests .

## Start of a proper name or abbreviation (18)

A whole word that begins a multi-word proper name, team, title, or abbreviation, so the next token continues the name (e.g. 'New' in New York, 'Little' in Little Rock, 'Bulls', 'AHL', 'Eaton' before Place, 'Grand' in Grand Admiral). Also covers a single name token like Scott or Peter.

- p1.0 (-0.800) [prose] Sippy , the⟦ New⟧ York Times said that Sholay " revolutionized Hindi filmmaking and brought true professionalism to Indian script writing "
- p1.4 (-0.585) [prose] On November 1 , 1994 , his number 23 was retired by the⟦ Bulls⟧ in a ceremony that included the erection of a permanent sculpture known as The Spirit outside the new United Center .
- p3.4 (-0.270) [prose] He was posted to⟦ No⟧.

## Modifier, relative word, or participle (15)

A word between a noun and its verb or head noun: an adjective or adverb (mixed, guest, often, behind, more), a relative 'that' or 'who', or a participle (placing, broken, Guards 'Rifle') after which a particle or noun is predicted.

- p1.2 (-0.681) [prose] In the Treaty of Saint @-@ Germain @-@ en @-@ Laye , the transfer was not recognized ; instead , Zrínyi was given to Italy and⟦ broken⟧ up for scrap .
- p3.3 (-0.277) [prose] As was the case with Baby Mama , although both of these films received generally⟦ mixed⟧ reviews , Fey 's performances were well received by film critics .
- p1.3 (-0.600) [prose] From September to November 2008 , Fey made multiple⟦ guest⟧ appearances on SNL to perform a series of parodies of Republican vice @-@ presidential candidate Sarah Palin .

## Code def signature (12)

A token in a Python def line: the 'def' keyword, the function name, or the punctuation or parameter just inside the parentheses (e.g. 'def', '(strings', ':' after a parameter, ',' between parameters). The model is writing a function header.

- p3.7 (-0.246) [code] def parse_nested_parens(paren_string⟦:⟧ str) -> List[int]:
- p0.5 (-3.602) [code] def decode_shift⟦(s⟧: str):
- p1.4 (-0.555) [code] def concatenate⟦(strings⟧: List[str]) -> str:

## Symbol inside a number or @-@ compound (9)

The '@' or hyphen token in the corpus's @-@, @.@ or @,@ markup, which joins a hyphenated compound or separates digits of a number (e.g. the '@' in 'three @-@ dollar' or 'SS @-@ N @-@ 1'). The next token is the matching hyphen or digit group.

- p3.3 (-0.281) [prose] Ashbee noted that their close clustering in the same area was reminiscent of the megalithic tomb⟦ @⟧-@ shrine traditions of continental Northern Europe , and emphasised that the Medway Megaliths were a regional manifestation of a tradition widespread across Early Neolithic Europe .
- p4.7 (-0.192) [prose] At the RAAF 's 2003 History Conference , Air Commodore Mark Lax , recalling Eaton 's search⟦ @⟧-@ and @-@ rescue missions between the wars , commented : " Today , we might think of Eaton perhaps as the pioneer of our contribution to assistance to the civil community — a tradition that continues
- p2.9 (-0.316) [prose] For the reverse , Longacre adapted the " agricultural wreath " he had created for the reverse of the three⟦ @⟧-@ dollar piece , composed of cotton , corn , tobacco , and wheat , blending the produce of North and South .

## Number or unit after a quantity (9)

A digit, unit, noun, or spacing/parenthesis token that comes right after a number or ordinal, such as the unit after a measurement ('m', 'points', 'men'), a digit completing a year, or the space before a unit number ('35th', '79 Wing', '24th').

- p2.2 (-0.400) [prose] Zrínyi was 138 @.@ 8 m ( 455 ft 4 in ) long , and had a beam of 24 @.@ 6⟦ m⟧ ( 80 ft 8 in ) and a draft of 8 @.@ 1 m ( 26 ft 9 in ) .
- p1.8 (-0.461) [prose] Among his numerous accomplishments , Jordan holds the NBA records for highest career regular season scoring average ( 30 @.@ 12 points per game ) and highest career playoff scoring average ( 33 @.@ 45⟦ points⟧ per game ) .
- p2.6 (-0.347) [prose] Jordan 's brother James retired in 2006 as the Command Sergeant Major of the⟦ ⟧35th Signal Brigade of the XVIII Airborne Corps in the U.S.

## Punctuation, apostrophe, or conjunction in prose (8)

A comma, apostrophe before s, slash, parenthesis, or 'and' that ends a clause or joins two clauses or items in running prose (e.g. the comma after a date, the 's' after King's, 'and' between two noun phrases). The next token starts a new clause or list item.

- p4.1 (-0.223) [prose] , Frank Zappa , Broadway musicals , ABBA , new @-@ age music , Zoviet France , King 's X , Morbid Angel , Barkmarket , Grotus , Jane '⟦s⟧ Addiction , Metallica , Cop Shoot Cop and Fear Factory as his influences , and has also expressed his admiration for Meshuggah on several occasions , calling them " the best metal band on the planet
- p2.7 (-0.343) [prose] She served with the Second Division of the Austro @-@ Hungarian Navy 's battleships⟦ and⟧ shelled Senigallia as part of the bombardment of the key seaport of Ancona , Italy , during May 1915 .
- p2.4 (-0.372) [prose] In Rolling Stone Magazine⟦ '⟧s February , 2015 appraisal of all 141 SNL cast members to date , Fey was ranked third in importance ( behind John Belushi and Eddie Murphy ) .

## other (1)

Code body token inside a list comprehension condition ('if i % 3') that does not match the other code groups.

- p0.4 (-8.391) [code] l = [l[i] for i in range(len(l)) if i % 3 != 0] ⏎     l = [l[i] for i in range(len(l)) if⟦ i⟧ % 3 == 0]
