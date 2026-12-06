# Neuron 937, below tail: blind grouping by one Haiku judge

200 random tail tokens; 0 left unplaced, 0 placed twice.

| group | n | percentile median [p10, p90] | code | intact p1.1 (p0.6-1.6) | p5/p95 p0.6 (p0.3-0.9) |
| --- | ---: | --- | ---: | ---: | ---: |
| Digit, space, or unit inside a number, year, or measurement (prose) | 43 | p3.3 [p1.5, p4.6] | 0 | 3 | 2 |
| Word fragment or name part (prose) | 39 | p1.3 [p0.5, p4.7] | 0 | 15 | 12 |
| Example input value in a docstring (code) | 38 | p2.1 [p0.5, p3.9] | 38 | 9 | 10 |
| WikiText joiner inside @-@, @,@, or @.@ (prose) | 28 | p2.8 [p1.0, p4.4] | 0 | 6 | 2 |
| Code body: operator, index, or keyword in a statement (code) | 19 | p2.0 [p0.4, p4.2] | 19 | 2 | 5 |
| Function signature or type annotation (code) | 9 | p2.7 [p2.0, p4.1] | 9 | 1 | 0 |
| Expected output or answer in a docstring (code) | 8 | p3.5 [p0.4, p4.4] | 8 | 1 | 1 |
| Docstring prose inside code | 8 | p1.6 [p0.5, p4.2] | 8 | 3 | 1 |
| Placeholder solution comment (code) | 3 | p4.7 [p1.6, p4.9] | 3 | 1 | 1 |
| Grade table row (code) | 3 | p2.6 [p1.4, p3.3] | 3 | 1 | 0 |
| other | 2 | p1.8 [p1.7, p1.8] | 0 | 0 | 0 |
| all | 200 | | 88 | 42 | 34 |

## Digit, space, or unit inside a number, year, or measurement (prose) (43)

The marked token is a digit of a year or count (for example the '0' in '2003' or the '9' in '1895'), or the space or unit right before or after a number (for example '$ 20', '91 cm', '3 - 2', '1,000 - 5,000'). The model is continuing a numeric value.

- p2.8 (-1.160) [prose] The Feast of the Goat ( Spanish : La fiesta del chivo , ⟦2⟧000 ) is a novel by the Peruvian Nobel Prize in Literature laureate Mario Vargas Llosa .
- p1.1 (-1.494) [prose] The 1806 Great Coastal hurricane was a severe and damaging storm along the East Coast of the United States which produced upwards of 36 in ( 91⟦ cm⟧ ) of rainfall in parts of Massachusetts .
- p2.0 (-1.275) [prose] This second phase probably began in 3730 – 3540 cal BCE ( 95 % probability ) or 3670 – ⟦3⟧560 cal BCE ( 68 % probability ) .

## Word fragment or name part (prose) (39)

The marked token is a piece of a split word, surname, place name, or multi-word title, such as the middle or end of 'Kavkaz', 'Sh|ol|ay', 'Ne|ot|rygon', or the second half of 'stilbene oxide' or 'Battles of Aubers'. The model is completing a name or word it is already in the middle of.

- p0.8 (-1.622) [prose] Krasnyi Kav⟦k⟧az , in company with the cruisers Chervona Ukraina , Komintern and a number of destroyers , laid down a defensive mine barrage protecting the Black Sea Fleet base at Sevastopol on 22 June .
- p2.7 (-1.170) [prose] In addition to his fear of " anarchy " ,⟦ Est⟧añol was also worried that the social revolution would lead to a military intervention by the United States .
- p0.5 (-1.898) [prose] Shown below are several of the most successful catalysts along with the yields and enantiomeric excess for their use in synthesis of ( E ) -stilbene⟦ oxide⟧ .

## Example input value in a docstring (code) (38)

The marked token is a comma, space, bracket, quote, or digit inside the argument list or list literal of a doctest-style example call or spec example, such as 'f([1, 2, 3], 9)' or 'remove_vowels("aaaaa")'. The model is predicting the next argument value or separator.

- p1.6 (-1.352) [code] will_it_fly([3, 2, 3],⟦ ⟧9) �� True
- p1.4 (-1.413) [code] to the values of the corresponding indicies of l, but sorted. ⏎     >>> sort_third([1⟦,⟧ 2, 3])
- p1.7 (-1.349) [code] fruit_distribution("5 apples and 6 oranges", 19) ->19 - 5 - 6 = 8 ⏎     fruit_distribution("0 apples and 1 oranges",3⟦)⟧ -> 3 - 0 - 1 = 2

## WikiText joiner inside @-@, @,@, or @.@ (prose) (28)

The marked token is the '@', '-', ',', or '.' inside the spaced-out punctuation that wiki text uses for hyphens, thousands separators, and decimals ('two @-@ year', '114 @,@ 000', '6 @.@ 8'). The model is predicting the next piece of a compound or number inside that pattern.

- p0.7 (-1.684) [prose] Markgraf displaced 25 @,@ 796 t ( 25 @,@ 389 long tons ) as built and 28 @,@ 600 t ( 28 @,@⟦ ⟧100 long tons ) fully loaded , with a length of 175 @.@ 4 m ( 575 ft 6 in ) , a beam of 19 @.@ 5 m ( 64 ft 0 in ) and a draft of 9 @.@ 19 m ( 30 ft 2 in ) .
- p1.7 (-1.335) [prose] The planet and its star were presented along with WASP @⟦-⟧@ 45b and WASP @-@ 46b on May 17 , 2011 by a team of scientists testing the idea that Hot Jupiters tend to have circular orbits , an assumption that is made when the orbital eccentricity of such plane
- p2.7 (-1.166) [prose] Jordan is a two⟦ @⟧-@ time inductee into the Basketball Hall of Fame , having been enshrined in 2009 for his individual career , and again in 2010 as part of the group induction of the 1992 United States men 's Olympic

## Code body: operator, index, or keyword in a statement (code) (19)

The marked token is inside a function body, such as a conditional 'else' or 'if', an arithmetic operator (*, %, ==), an index expression like 's[i + 1]' or 'l[i - 1]', a range or len argument, or a parenthesis that closes a sub-expression. The model is predicting the next operator, index, or argument within the statement.

- p4.8 (-0.936) [code] # Your code here ⏎     return "1"⟦ if⟧ N == 1 else "1" + solve(N - 1)
- p0.5 (-1.962) [code] return True ⏎     if q == [1⟦0⟧]:
- p0.5 (-1.789) [code] return lst1 ⏎    ⟦ else⟧:

## Function signature or type annotation (code) (9)

The marked token is in a 'def' line, a parameter name, or a type hint such as 'x: int', 'List[float]', or '-> List[str]'. The model is predicting the next parameter, type, or return annotation.

- p2.2 (-1.250) [code] def find_closest_elements(numbers: List[float⟦])⟧ -> Tuple[float, float]:
- p4.1 (-1.003) [code] def filter_by_prefix(strings: List[str],⟦ prefix⟧: str) -> List[str]:
- p4.4 (-0.969) [code] def add(x: int, y:⟦ int⟧):

## Expected output or answer in a docstring (code) (8)

The marked token is the first part of an example's expected return value, such as the result after '=>', '->', or the line break before a quoted answer like 'bcdf' or '111'. The model is predicting the expected result of the call.

- p3.4 (-1.076) [code] is_simple_power(8, 2) => true ⏎     is_simple_power(3, 2)⟦ =>⟧ false
- p0.1 (-10.336) [code] >>> separate_paren_groups('( ) (( )) (( )( ))') ⏎     ['()', '(())', '(()⟦())⟧']
- p1.3 (-1.434) [code] >>> change_base(7, 2) ⏎    ⟦ '⟧111'

## Docstring prose inside code (8)

The marked token is in a plain-English sentence of a function docstring, such as 'Assume n > 1', 'You are given a string s', 'there are three distinct elements', or 'shift the digits right by shift'. The model is continuing the natural-language description, not code.

- p1.8 (-1.314) [code] def largest_prime_factor(n: int): ⏎     """Return the largest prime factor of n. Assume n⟦ >⟧ 1 and is not a prime.
- p1.3 (-1.438) [code] So you have to determine a number of the following digits: 2, 3, 5, 7,  ⏎     B (=decimal ⟦1⟧1), D (=decimal 13).
- p0.0 (-12.453) [code] Given lst, and integer x, find integers x in the list, ⏎     and return list of tuples⟦,⟧ [(x1, y1), (x2, y2) ...] such that

## Placeholder solution comment (code) (3)

The marked token is inside the template comment '# Your code here', at the point where the model is predicting the start of the next line or the end of the comment.

- p0.8 (-1.623) [code] # Your code here. ⏎     # Your code⟦ here⟧.
- p4.7 (-0.943) [code] # Your code here. ⏎     # Your code here⟦. ⏎ ⟧    # Your code here.
- p4.9 (-0.923) [code] # Your code here. ⏎     # Your code here⟦. ⏎ ⟧    # Your code here.

## Grade table row (code) (3)

The marked token is a letter grade or number in a GPA-to-letter-grade table, such as '> 2.3 B-' or '> 3.0 B+'. The model is predicting the next grade boundary or letter.

- p3.5 (-1.070) [code] > 2.3                B- ⏎            ⟦ >⟧ 2.0                C+
- p1.1 (-1.493) [code] > 3.3                A-  ⏎             > 3⟦.⟧0                B+
- p2.6 (-1.186) [code] > 2.7                B  ⏎             > ⟦2⟧.3                B-

## other (2)

No consistent rule: a single common word that continues a phrase ('Foot and I.', 'each' in 'one warhead each').

- p1.9 (-1.309) [prose] Foot and⟦ I⟧.
- p1.7 (-1.340) [prose] The submarines have four launch tubes in their hump and can carry up to 12 K @-@ 15 Sagarika missiles with one warhead⟦ each⟧ ( with a range of 750 km or 470 mi ) or 4 K @-@ 4 missiles ( with a range of 3 @,@ 500 km or 2 @,@ 200 mi ) .
