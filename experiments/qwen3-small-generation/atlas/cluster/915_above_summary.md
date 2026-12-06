# Neuron 915, above tail: blind grouping by one Haiku judge

200 random tail tokens; 0 left unplaced, 0 placed twice.

| group | n | percentile median [p10, p90] | code | intact p99.5 (p99.2-99.8) | learned p99.4 (p99.1-99.7) |
| --- | ---: | --- | ---: | ---: | ---: |
| word piece inside a split word or name | 37 | p98.0 [p95.8, p99.5] | 1 | 7 | 6 |
| content word completing a phrase | 33 | p98.7 [p95.7, p99.6] | 23 | 12 | 10 |
| determiner opening a noun phrase | 23 | p98.2 [p96.2, p99.5] | 5 | 6 | 7 |
| space before a number | 22 | p97.0 [p95.8, p97.6] | 8 | 0 | 0 |
| verb, preposition, or conjunction | 18 | p96.4 [p95.2, p98.8] | 2 | 1 | 1 |
| digit inside a number or list literal | 15 | p96.2 [p95.3, p98.4] | 8 | 0 | 0 |
| code punctuation or operator in an expression | 12 | p97.0 [p95.7, p98.2] | 12 | 0 | 0 |
| identifier in code | 12 | p99.1 [p97.3, p99.5] | 12 | 5 | 5 |
| line break or indentation | 10 | p97.0 [p96.1, p99.6] | 9 | 2 | 2 |
| proper name word | 10 | p96.8 [p95.8, p97.8] | 0 | 1 | 1 |
| punctuation or symbol in prose | 8 | p97.1 [p96.2, p98.7] | 0 | 1 | 1 |
| all | 200 | | 80 | 35 | 33 |

## word piece inside a split word or name (37)

The marked token is a partial piece of a word or proper name split across tokens (e.g. 'Le' in 'Leitz', 'apprent' in 'apprenticing'), so the model predicts the rest of the same word or name.

- p98.3 (+1.479) [prose] The song was performed by Pet Shop Boys at the 2012 Summer Olympics closing ceremony and was included as part of the soundtrack of the 2013 game Grand Theft Auto V on the⟦ Non⟧ @-@ Stop @-@ Pop radio station .
- p99.6 (+6.367) [prose] The development of an enant⟦io⟧selective ( i.e.
- p95.7 (+0.960) [prose] As a result of these modifications , the original library was moved to the Pont⟦if⟧ical Academy Lincei , and the old meteorological and seismic instruments were shifted to the Valle di Pompei observatory .

## content word completing a phrase (33)

The marked token is a noun, adjective, or adverb that completes a noun phrase in prose or a docstring (e.g. 'the holiday', 'the largest', 'a list', 'the value'), so the model predicts the next word of the phrase or clause.

- p98.3 (+1.494) [code] def circular_shift(x, shift): ⏎     """Circular shift the digits of the integer x, shift the digits right by⟦ shift⟧
- p98.4 (+1.552) [code] def is_multiply_prime(a): ⏎     """Write a⟦ function⟧ that returns true if the given number is the multiplication of 3 prime numbers
- p99.7 (+10.883) [code] """ Given list of numbers (of at least two elements), apply a linear transform to that list, ⏎     such that the smallest number will become 0 and the⟦ largest⟧ will become 1

## determiner opening a noun phrase (23)

The marked token is an article or determiner (a, an, the, A, her, any) right after a verb, preposition, or sentence start, so the model predicts an adjective or noun next.

- p99.9 (+16.422) [code] new_length = length - shift + length % shift ⏎     # Pad⟦ the⟧ string with leading zeros if necessary
- p99.0 (+2.000) [prose] It includes⟦ a⟧ chapel at the north end .
- p98.2 (+1.464) [prose] The tail is short , barely exceeding the length of the disc when intact , and has⟦ a⟧ broad and flattened base leading to usually two stinging spines .

## space before a number (22)

The marked token is a blank space (or a bracket/paren joined to a space) directly before a number, so the model predicts a digit next. Covers list or argument positions in code and numbers in prose such as scores, years, and counts.

- p97.0 (+1.108) [prose] Jordan averaged a league leading 33 @.@ 6 ppg on⟦ ⟧52 @.@ 6 % shooting , to go with 6 @.@ 9 rpg and 6 @.@ 3 apg in leading the Bulls to a 55 – 27 record .
- p97.4 (+1.193) [code] Examples: ⏎         search([4,⟦ ⟧1, 2, 2, 3, 1]) == 2
- p97.1 (+1.127) [prose] Set about 1800 , Groundsel and Necklaces (⟦ ⟧1943 ) tells of a girl named Jenny who rescues her family from poverty through the agency of the fairies .

## verb, preposition, or conjunction (18)

The marked token is a verb after a subject or modal, or a preposition or conjunction after a noun or verb (with, for, of, than, and), so the model predicts an object, complement, or next phrase.

- p95.2 (+0.913) [prose] She illustrated magazine covers , dust jackets , and produced series of postcards for Raphael Tuck and other publishers⟦ such⟧ as Picturesque Children of the Allies ( 1915 ) , Seaside Holidays ( 1918 ) , and Shakespeare 's Boy and Girl Characters ( 1917 , 1920 ) .
- p95.1 (+0.909) [prose] The trade received a positive response in Columbus from fans and management who felt they finally had a number one center to play⟦ alongside⟧ of their best player , Rick Nash .
- p97.6 (+1.238) [prose] Males and females⟦ reach⟧ sexual maturity at disc widths of 20 – 21 cm ( 7 @.@ 9 – 8 @.@ 3 in ) and 18 – 19 cm ( 7 @.@ 1 – 7 @.@ 5 in ) respectively .

## digit inside a number or list literal (15)

The marked token is a single digit inside a number, year, or code literal (list element, index, or argument), so the model is mid-number and predicts more digits or the end of the number.

- p98.7 (+1.721) [code] 3 ⏎     >>> median([-10, ⟦4⟧, 6, 1000, 10, 20])
- p96.0 (+0.982) [prose] Jordan also holds the top career regular season and playoff scoring averages of 30 @.@ 1 and 3⟦3⟧ @.@ 4 points per game , respectively .
- p97.0 (+1.121) [code] return True ⏎     if q == [1⟦9⟧]:

## code punctuation or operator in an expression (12)

The marked token is an operator, comma, colon, or opening bracket/paren inside a code expression, call, or list literal, such as '+', '*', '>', '<', a comma between list values, or '(' before an argument.

- p97.1 (+1.126) [code] for k in range(j+1, len(l)): ⏎                 if l[i]⟦ +⟧ l[j] + l[k] == 0:
- p98.1 (+1.387) [code] 1 ⏎     >>> greatest_common_divisor⟦(⟧25, 15)
- p96.5 (+1.045) [code] total_match(['hi', 'admin'], ['hI', 'Hi']) �� ['hI', 'Hi'] ⏎     total_match(['hi', 'admin'], ['hi', 'hi', 'admin', 'project']) �� ['hi',⟦ '⟧admin']

## identifier in code (12)

The marked token is a function name, parameter, or variable name inside a def line, call, or code string, where the model predicts the rest of the identifier or the next argument.

- p99.3 (+2.576) [code] def pl⟦uck⟧(arr):
- p98.1 (+1.422) [code] if xs[4] > 0: ⏎         raise ValueError("⟦xs⟧ must have largest non zero coefficient")
- p97.2 (+1.147) [code] def⟦ sort⟧_third(l: list):

## line break or indentation (10)

The marked token is a newline, indentation run, or whitespace at a line end or start in code or docstring text, where the model predicts the next line or block.

- p98.0 (+1.354) [code] """ ⏎     if not lst⟦: ⏎ ⟧        return None
- p98.4 (+1.514) [code] def string_sequence(n: int) -> str: ⏎    ⟦ """⟧ Return a string containing space-delimited numbers starting from 0 upto n inclusive.
- p96.2 (+1.001) [code] """Given a positive integer N, return the total sum of its digits in binary. ⏎ ⟦     ⏎ ⟧    Example

## proper name word (10)

The marked token is a whole word that is part of a person, place, or title name (e.g. 'Douglas', 'Peter', 'Ciudad', 'High Seas', 'Set animal'), where the model predicts more of the name.

- p95.4 (+0.934) [prose] After Germany 's defeat in the war and the signing of the Armistice in November 1918 , Markgraf and most of the capital ships of the⟦ High⟧ Seas Fleet were interned by the Royal Navy in Scapa Flow .
- p95.9 (+0.978) [prose] In 1880 ,⟦ Douglas⟧ MacArthur was born on the northwest upper floor of this building while his father , Captain Arthur MacArthur , was stationed there .
- p97.4 (+1.195) [prose] A film version of the novel was released in 2005 , starring Isabella Rossellini ,⟦ Paul⟧ Freeman , and Tomas Milian .

## punctuation or symbol in prose (8)

The marked token is a comma, period, hyphen, dash, quote, or @-@ symbol in running prose or a name, where the model predicts the next clause, word, or sentence.

- p96.8 (+1.076) [prose] The Mint Director agreed , and after viewing a model of the head on the obverse⟦ ,⟧ authorized Longacre to proceed with preparation of dies .
- p99.4 (+2.771) [prose] In 2011 Bernard Diederich , author of the 1978 non @⟦-⟧@ fiction book Trujillo .
- p97.1 (+1.138) [prose] " After the personnel changes , the Blue Jackets closed out the month with a three⟦ @⟧-@ game losing streak .
