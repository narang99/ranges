# Layer 27 MLP neuron 915: atlas on the intact model

- Gate (overfit-2): keeps below p1.4 (-0.996) and above p96.5 (+1.044); replaces values between with the median.
- Percentiles are of the neuron's calibration activations (WikiText-2 train). Token in ⟦ ⟧; ⏎ is a newline.

| source | below lo | between | above hi |
| --- | ---: | ---: | ---: |
| general text (100030 tokens) | 1679 (1.7%) | 95338 (95.3%) | 3013 (3.0%) |
| code (HumanEval) (14964 tokens) | 1907 (12.7%) | 10441 (69.8%) | 2616 (17.5%) |

## Below p1.4 (kept, low tail)

### lowest values (12)

| value | source | context |
| ---: | --- | --- |
| p0.0 (-31.828) | HumanEval/66 | digitSum("woArBld") => 131 ⏎         digitSum("⟦a⟧AaaaXa") => 153 |
| p0.0 (-30.750) | HumanEval/64 | a word as input and returns the number of vowels in the string. ⏎    ⟦ V⟧owels in this case are 'a', 'e', 'i', 'o', 'u'. Here, 'y' is also a |
| p0.0 (-25.578) | wikitext | " Kurstin , who studied with jazz musician J⟦aki⟧ Byard at The New School for Jazz and Contemporary Music , recruited various jazz and soul musicians such as James Gadson , Kevin Dukes , Roy McCurdy , and Bill Withers to perform on the record to resonate a Memphis soul sound . |
| p0.0 (-21.266) | wikitext | Townsend soon landed a second touring gig , this time with the opening band of Vai 's tour , the Wild⟦he⟧arts . |
| p0.0 (-21.234) | HumanEval/69 | zero, and has a frequency greater than or equal to the value of the integer itself.  ⏎     The frequency of an integer is⟦ the⟧ number of times it appears in the list. |
| p0.0 (-20.797) | wikitext | Shortly afterward , the label introduced him to musician Steve⟦ V⟧ai . |
| p0.0 (-20.156) | wikitext | In the deal , Columbus acquired defenseman⟦ Jack⟧ Johnson and a first @-@ round draft pick ; the team was given the choice of taking the pick in either 2012 or 2013 . |
| p0.1 (-19.922) | wikitext | While touring with the Wild⟦he⟧arts , Townsend received a phone call from an A & R representative for Roadrunner Records , expressing an interest in his demos and an intention to sign him . |
| p0.1 (-18.000) | wikitext | The coin had three types over its lifetime , all designed by Mint Chief En⟦gr⟧aver James B. |
| p0.1 (-17.734) | wikitext | However , a 2005 rift in the Jewish Community of Zagreb resulted in formation of a⟦ spl⟧inter Jewish community , Bet Israel , led by Ivo and Slavko Goldstein . |
| p0.1 (-17.703) | wikitext | In a 2012 phylogenetic analysis based on mitochondrial⟦ and⟧ nuclear DNA , the plain maskray and the Ningaloo maskray ( N. |
| p0.1 (-17.141) | wikitext | The 54 saves by Phoenix goaltender⟦ Mike⟧ Smith set an NHL record for a regulation shutout . |

### random tokens in this range (12)

| value | source | context |
| ---: | --- | --- |
| p1.1 (-1.195) | wikitext | Fey 's mother , who was born in Piraeus , Greece , is the daughter of Greek immigrants : Vasiliki Kourelakou⟦ ,⟧ Fey 's maternal grandmother , left Petrina , Laconia , Greece on her own , arriving in the United States in February 1921 . |
| p1.1 (-1.208) | HumanEval/76 | is_simple_power(2, 2) => true ⏎     is_simple_power(8, 2) => true⟦ ⏎ ⟧    is_simple_power(3, 2) => false |
| p1.3 (-1.076) | wikitext | Jordan led the league in scoring with 30 @.@ 4 ppg , and won the league 's⟦ regular⟧ season and All @-@ Star Game MVP awards . |
| p0.3 (-10.438) | wikitext | In a 2012 phylogenetic analysis based on mitochondrial and⟦ nuclear⟧ DNA , the plain maskray and the Ningaloo maskray ( N. |
| p0.5 (-2.525) | HumanEval/1 | # Your code here ⏎    ⟦ pass⟧ |
| p0.7 (-1.932) | wikitext | Counsel for the Commonwealth of Pennsylvania , joined by the office of the Governor⟦ ,⟧ argued that the constitution did not require the holding of primary elections to fill vacancies , and that the statute " protected valid and compelling state interests in protecting the validity of the electoral process and limiting the term of a [ governor- ] appointed Senator " . |
| p1.0 (-1.311) | HumanEval/35 | 123 ⏎ ⟦   ⟧ """ |
| p0.5 (-2.957) | HumanEval/75 | return False ⏎     for i in range(2⟦,⟧ a): |
| p1.0 (-1.356) | wikitext | In 1988 , Jordan was honored with the NBA 's Defensive Player of the Year Award and became the first NBA player to win both the Defensive Player of the Year and MVP awards in a career ( since equaled⟦ by⟧ Hakeem Olajuwon , David Robinson , and Kevin Garnett ; Olajuwon is the only player other than Jordan to win both during the same season ) . |
| p0.5 (-2.955) | HumanEval/49 | """ ⏎     return pow(n⟦,⟧ p, p) |
| p0.7 (-1.949) | wikitext | , a member of the Pennsylvanian electorate and potential candidate , challenged the constitutionality of this law , claiming that it violated his rights under the Fourteenth and Seventeenth Amendments⟦ .⟧ |
| p0.8 (-1.869) | wikitext | In 1941 , she completed oil panels on the subject of the⟦ seven⟧ sacraments for the baptismal font at St. |

## Between (replaced)

### nearest the median (12)

| value | source | context |
| ---: | --- | --- |
| p50.0 (+0.094) | wikitext | She appeared as a guest judge on the November 25 , 2007⟦ episode⟧ of the Food Network program Iron Chef America . |
| p50.0 (+0.094) | wikitext | She has been the cover model for many Indian editions of magazines , including : Vogue , FHM⟦ ,⟧ Maxim , Cosmopolitan , Grazia , Elle , Verve , Harper 's Bazaar , Women 's Health , and L 'Officiel among others . |
| p50.0 (+0.094) | wikitext | Wharves and vessels endured moderate damage , with⟦ many⟧ ships wrecked on North Carolinan barrier islands . |
| p50.0 (+0.094) | wikitext | Fey 's mother , who was born in Piraeus , Greece , is the daughter of Greek immigrants : Vasiliki Kourelakou , Fey 's maternal grandmother , left Petrina , Laconia , Greece on her own , arriving in the United States in February 1921⟦ .⟧ |
| p50.0 (+0.094) | wikitext | ki , Leon Chwistek , Zuzanna Ginczanka , Halina Górska , Mieczysław Jastrun , Stefan Jędrychowski , Stanisław Jerzy Lec , Tadeusz Łopalewski , Juliusz Kleiner , Jan Kott , Jalu Kurek , Karol Kuryluk , Leopold Lewin , Anatol Mikułko , Jerzy Pański , Leon Pasternak , Julian Przyboś , Jerzy Putrament ,⟦ Jer⟧zy Rawicz , Adolf Rudnicki , Włodzimierz Słobodnik , Włodzimierz Sokorski , Elżbieta Szemplińska , Anatol Stern , Julian Stryjkowski , Lucjan Szenwald , Leopold Tyrmand , Wanda Wasilewska , Stanisław Wasilewski , Adam Ważyk , Aleks |
| p50.0 (+0.094) | wikitext | After Deconstruction and Ghost , Townsend announced a new album , Casualties of Cool , with which he started to⟦ work⟧ after the release of Epicloud . |
| p50.0 (+0.094) | wikitext | Some other historians attribute the construction to the Kalachuris ( late 5th to 6th century ) , who may have had a feudal⟦ relationship⟧ with the Konkan Mauryas . |
| p50.0 (+0.094) | wikitext | He quickly became a fan favorite even in opposing arenas , and appeared on the cover of Sports⟦ Illustrated⟧ with the heading " A Star Is Born " just over a month into his professional career . |
| p50.0 (+0.094) | wikitext | Multiple DLC maps ,⟦ featuring⟧ additional missions and recruitable characters , were released between February and April 2011 . |
| p50.0 (+0.094) | wikitext | The loss of three⟦ destroy⟧ers attempting to interdict the German evacuation of the Taman Bridgehead on 6 October 1943 caused Stalin to forbid the deployment of large naval units without his express permission and this meant the end of Krasnyi Kavkaz 's active participation in the war . |
| p50.0 (+0.094) | wikitext | His plans were to make the Gregorian Tower into a historical tower and to record and carry out observations at the second tower by linking the two towers along the fortified wall with a 83 metres ( 272 ft ) iron bridge spanning the gap .⟦ At⟧ the west end of this bridge , a four @-@ inch equatorial was installed on semicircular bastion . |
| p50.0 (+0.094) | wikitext | In terms of size , WASP⟦ @⟧-@ 44 has a radius that is 0 @.@ 927 times that of the Sun . |

### random tokens in this range (12)

| value | source | context |
| ---: | --- | --- |
| p28.9 (-0.052) | wikitext | This " countless⟦ stones⟧ " motif is not unique to this particular site , and can be found at various other megalithic monuments in Britain . |
| p54.6 (+0.130) | wikitext | There were over 1 @,@ 000 underground newspapers ; among the most important were the Biuletyn Informacyjny of Armia Krajowa and Rz⟦ecz⟧pospolita of the Government Delegation for Poland . |
| p27.2 (-0.065) | wikitext | The team took an x @-@ ray and found a large black shadow⟦ in⟧ his chest . |
| p94.7 (+0.873) | wikitext | Barker 's mother died in 1960 , and , in 1961 , Barker moved from 23 The Waldrons to⟦ ⟧6 Duppas Avenue in Croydon . |
| p41.3 (+0.035) | wikitext | As all profits from Polish cinemas were officially directed toward German war production , attendance was discouraged by the Polish underground ; a⟦ famous⟧ underground slogan declared : " Tylko świnie siedzą w kinie " ( " Only pigs attend the movies " ) . |
| p17.0 (-0.179) | wikitext | In addition , because of⟦ her⟧ academic study of the history of the Trujillo regime , Urania is also confronting the memory of the regime for the country as a whole . |
| p65.0 (+0.227) | wikitext | For addition of sulfur ylides to enones , higher 1 @,@⟦ ⟧4 @-@ selectivity is typically obtained with sulfoxonium reagents than with sulfonium reagents . |
| p44.2 (+0.056) | wikitext | There are short⟦ rows⟧ of thorns on the back and the base of the tail , but otherwise the skin is smooth . |
| p68.5 (+0.264) | wikitext | The worship of⟦ some⟧ Egyptian gods spread to neighboring lands , especially to Canaan and Nubia during the New Kingdom , when those regions were under pharaonic control . |
| p78.3 (+0.390) | HumanEval/17 | Here is a legend: ⏎     'o' -⟦ whole⟧ note, lasts four beats |
| p43.8 (+0.053) | wikitext | The niche is 4 m ( 13 ft ) wide⟦ and⟧ 3 @.@ 4 m ( 11 ft ) high and set low on the wall . |
| p57.7 (+0.158) | HumanEval/13 | while b != 0: ⏎         a, b = b⟦,⟧ a % b |

## Above p96.5 (kept, high tail)

### highest values (12)

| value | source | context |
| ---: | --- | --- |
| p100.0 (+48.406) | HumanEval/10 | return string ⏎     if is_pal⟦indrome⟧(string): |
| p100.0 (+44.000) | HumanEval/82 | else: ⏎         for i in range(2,⟦ len⟧(string)): |
| p100.0 (+37.312) | HumanEval/82 | return False ⏎     elif⟦ len⟧(string) == 2: |
| p100.0 (+35.500) | HumanEval/23 | """ ⏎     return⟦ len⟧(string) |
| p100.0 (+33.844) | HumanEval/14 | """ ⏎     return [string[:i] for i in range(1,⟦ len⟧(string) + 1)] |
| p100.0 (+33.125) | HumanEval/10 | Algorithm idea is simple: ⏎     - Find the longest postfix of⟦ supplied⟧ string that is a palindrome. |
| p100.0 (+30.875) | HumanEval/82 | for i in range(2, len(string)): ⏎             if⟦ len⟧(string) % i == 0: |
| p100.0 (+30.547) | HumanEval/23 | def strlen(string: str) -> int: ⏎     """ Return length of⟦ given⟧ string |
| p100.0 (+29.391) | HumanEval/10 | def is_palindrome(string: str) -> bool: ⏎     """ Test if⟦ given⟧ string is a palindrome """ |
| p100.0 (+29.125) | HumanEval/10 | if is_palindrome(string): ⏎        ⟦ return⟧ string |
| p100.0 (+28.984) | HumanEval/38 | """ ⏎     takes as input string encoded with encode_cyclic function. Returns⟦ decoded⟧ string. |
| p100.0 (+28.797) | HumanEval/50 | """ ⏎     takes as input string encoded with encode_shift function. Returns⟦ decoded⟧ string. |

### random tokens in this range (12)

| value | source | context |
| ---: | --- | --- |
| p97.8 (+1.304) | HumanEval/78 | digits that are primes (prime number, or a prime, is a natural number  ⏎     greater than⟦ ⟧1 that is not a product of two smaller natural numbers). |
| p99.7 (+10.102) | HumanEval/6 | """ Input to this function is a string represented multiple groups for nested parentheses separated by spaces. ⏎     For⟦ each⟧ of the group, output the deepest level of nesting of parentheses. |
| p99.6 (+5.621) | HumanEval/68 | your task is to pluck one of the nodes and return it. ⏎     The plucked node should be the node with the smallest even⟦ value⟧. |
| p97.4 (+1.197) | wikitext | He spent⟦ a⟧ year producing albums in absence of writing , but found it unrewarding and decided to " pick up the guitar and just write " . |
| p97.1 (+1.131) | HumanEval/32 | if xs[2] < 0: ⏎         raise ValueError("xs must have largest non zero coefficient⟦") ⏎ ⟧    if xs[2] > 0: |
| p98.6 (+1.701) | wikitext | The second⟦ left⟧ hand depicts a |
| p97.3 (+1.171) | wikitext | In his first Finals appearance , Jordan posted per game averages of 31 @.@ 2 points⟦ on⟧ 56 % shooting from the field , 11 @.@ 4 assists , 6 @.@ 6 rebounds , 2 @.@ 8 steals and 1 @.@ 4 blocks . |
| p97.4 (+1.188) | wikitext | To the Egyptians , a place⟦ or⟧ object that was ���sr — " sacred " — was isolated and ritually pure , and thus fit for a god to inhabit . |
| p97.9 (+1.329) | wikitext | She was the 2009 national spokesperson for the Light the Night Walk , which benefits the Leukemia &⟦ L⟧ymphoma Society . |
| p96.8 (+1.087) | wikitext | Males and females reach sexual maturity at disc widths of 20 – 21 cm ( 7 @.@ 9 – 8 @.@ 3 in ) and 1⟦8⟧ – 19 cm ( 7 @.@ 1 – 7 @.@ 5 in ) respectively . |
| p99.5 (+4.645) | HumanEval/68 | Explanation: 0 is the smallest value, but  there are two zeros, ⏎                      so we will choose the⟦ first⟧ zero, which has the smallest index. |
| p99.3 (+2.576) | HumanEval/78 | a hexadecimal number as a string and counts the number of hexadecimal  ⏎     digits that are primes (prime number⟦,⟧ or a prime, is a natural number |
