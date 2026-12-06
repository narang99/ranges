# Layer 27 MLP neuron 1663: atlas on the intact model

- Gate (overfit-2): keeps below p4.1 (-0.841) and above p98.2 (+0.849); replaces values between with the median.
- Percentiles are of the neuron's calibration activations (WikiText-2 train). Token in ⟦ ⟧; ⏎ is a newline.

| source | below lo | between | above hi |
| --- | ---: | ---: | ---: |
| general text (100030 tokens) | 4261 (4.3%) | 94014 (94.0%) | 1755 (1.8%) |
| code (HumanEval) (14964 tokens) | 1674 (11.2%) | 12429 (83.1%) | 861 (5.8%) |

## Below p4.1 (kept, low tail)

### lowest values (12)

| value | source | context |
| ---: | --- | --- |
| p0.0 (-56.531) | HumanEval/50 | def decode_shift(s⟦:⟧ str): |
| p0.0 (-55.938) | HumanEval/54 | def same_chars(s0: str, s1⟦:⟧ str): |
| p0.0 (-55.344) | HumanEval/11 | def string_xor(a: str, b⟦:⟧ str) -> str: |
| p0.0 (-54.812) | HumanEval/27 | def flip_case(string: str)⟦ ->⟧ str: |
| p0.0 (-52.781) | HumanEval/38 | def decode_cyclic(s⟦:⟧ str): |
| p0.0 (-52.688) | HumanEval/18 | def how_many_times(string: str, substring⟦:⟧ str) -> int: |
| p0.0 (-51.625) | HumanEval/19 | def sort_numbers(numbers: str)⟦ ->⟧ str: |
| p0.0 (-51.281) | HumanEval/10 | def make_palindrome(string: str)⟦ ->⟧ str: |
| p0.0 (-48.938) | HumanEval/28 | def concatenate(strings:⟦ List⟧[str]) -> str: |
| p0.0 (-48.938) | HumanEval/10 | def make_palindrome(string⟦:⟧ str) -> str: |
| p0.0 (-48.156) | HumanEval/7 | def filter_by_substring(strings: List[str], substring: str) ->⟦ List⟧[str]: |
| p0.0 (-47.438) | HumanEval/29 | def filter_by_prefix(strings:⟦ List⟧[str], prefix: str) -> List[str]: |

### random tokens in this range (12)

| value | source | context |
| ---: | --- | --- |
| p0.5 (-4.395) | HumanEval/61 | def correct_bracketing(brackets: str): ⏎     """ brackets⟦ is⟧ a string of "(" and ")". |
| p3.1 (-0.953) | HumanEval/73 | Given an array arr of integers, find the minimum number of elements that ⏎     need to be changed to make the array palindromic. A palindromic array is⟦ an⟧ array that |
| p0.8 (-1.634) | wikitext | They credited her with " salvaging ' Update ' from a decade @-@ long losing streak , " and " slapping⟦ SN⟧L out of its late @-@ nineties coma . |
| p0.5 (-2.297) | wikitext | D⟦í⟧az resigned on May 25 , and interim president Francisco León de la Barra was the new incumbent . |
| p3.5 (-0.901) | wikitext | The freeway interchanges with Routes 2 and 102 at exit⟦ ⟧5 , a partial cloverleaf interchange . |
| p3.7 (-0.872) | wikitext | At 17 : 30 , König 's crew spotted both the I⟦ Sc⟧outing Group and the 1st Battlecruiser Squadron approaching . |
| p3.8 (-0.865) | wikitext | In April 2009 , Fey and Richmond purchased a US⟦ $⟧ 3 @.@ 4 million apartment on the Upper West Side in New York City . |
| p2.5 (-1.053) | wikitext | Barker was unable to pursue her art to any significant extent following her sister 's death , as all the care of her aged mother⟦ dev⟧olved upon her , but she did manage to begin planning a stained glass window design in her sister 's memory for St. |
| p0.8 (-1.595) | wikitext | The Bulls finished the season 38 –⟦ ⟧44 , and lost in the first round of the playoffs in four games to the Milwaukee Bucks . |
| p1.6 (-1.250) | wikitext | Díaz and his family , his vice president Corral , plus José Yves⟦ Lim⟧antour and Rosendo Pineda left Mexico for exile . |
| p0.5 (-2.852) | wikitext | This excavation revealed all⟦ the⟧ existing sarsens surrounding the monument , a number of which had previously been buried beneath earth . |
| p0.7 (-1.708) | wikitext | Urania escaped the crumbling Trujillo regime in 1961 by claiming she planned to study under the tutelage of⟦ n⟧uns in Michigan . |

## Between (replaced)

### nearest the median (12)

| value | source | context |
| ---: | --- | --- |
| p50.0 (-0.040) | wikitext | It was declared⟦ the⟧ " Film of the Millennium " by BBC India in 1999 . |
| p50.0 (-0.040) | wikitext | In recognition of his comeback attempt , the NHL named him the 1999⟦ winner⟧ of the Bill Masterton Memorial Trophy for dedication and perseverance , while the IHL renamed its Comeback Player of the Year award the John Cullen Award . |
| p50.0 (-0.040) | wikitext | He agreed to surrender the arsenal as long as the governor agreed to three⟦ provisions⟧ : |
| p50.0 (-0.040) | wikitext | But many festivals and other traditions of⟦ modern⟧ Egyptians , both Christian and Muslim , resemble the worship of their ancestors ' gods . |
| p50.0 (-0.040) | wikitext | Thus Isis , as the mother and protector of Horus , was a⟦ great⟧ healer as well as the patroness of kings . |
| p50.0 (-0.040) | wikitext | The Bulls finished with a 47 – 35 record , and advanced to⟦ the⟧ Eastern Conference Finals , defeating the Cavaliers and New York Knicks along the way . |
| p50.0 (-0.040) | wikitext | The Johnson – Corey – Chaykovsky reaction ( sometimes referred to as the Corey – Chaykovsky reaction or CCR ) is a chemical reaction used in organic chemistry for the synthesis of epoxides , aziridines , and cyclopropanes .⟦ It⟧ was discovered in 1961 by A. |
| p50.0 (-0.040) | wikitext | The Johnson – Corey – Chaykovsky reaction ( sometimes referred to as the Corey – Chaykovsky reaction or CCR ) is a chemical reaction used⟦ in⟧ organic chemistry for the synthesis of epoxides , aziridines , and cyclopropanes . |
| p50.0 (-0.040) | wikitext | The earliest textual evidence for it is found in an early sixteenth @-@ century document , where it applies to the stone circle of Stonehenge in Wiltshire , although in an early seventeenth @-@ century document it was⟦ being⟧ applied to The Hurlers , a set of three stone circles in Cornwall . |
| p50.0 (-0.040) | wikitext | Mario Vargas Llosa wrote of Trujillo 's machismo and treatment of women , " [ h ] e went to bed with his ministers ' wives , not only because he liked these ladies but because it was a way to test his⟦ ministers⟧ . |
| p50.0 (-0.040) | wikitext | Evans instead suggested an origin in⟦ Germany⟧ , and Ronald F. |
| p50.0 (-0.040) | HumanEval/72 | return True ⏎     if q == [1⟦9⟧]: |

### random tokens in this range (12)

| value | source | context |
| ---: | --- | --- |
| p8.6 (-0.593) | wikitext | Fey was among the Time 100 , a list of the 100 most influential people in the world , in 2007 and⟦ ⟧2009 , as selected annually by Time magazine . |
| p12.4 (-0.470) | HumanEval/34 | """Return sorted unique elements in a list ⏎     >>> unique([5, 3, 5, 2, 3, 3, 9, 0⟦,⟧ 123]) |
| p24.0 (-0.261) | wikitext | The highest recorded publication volume was an issue of Biuletyn Inform⟦acyj⟧ny printed in 43 @,@ 000 copies ; average volume of larger publication was 1 @,@ 000 – 5 @,@ 000 copies . |
| p45.3 (-0.067) | HumanEval/51 | '' ⏎     >>> remove_vowels('aa⟦B⟧AA') |
| p58.2 (+0.006) | HumanEval/43 | """ ⏎     pairs_sum_to_zero takes a list of integers as an input⟦. ⏎ ⟧    it returns True if there are two distinct elements in the list that |
| p47.3 (-0.056) | wikitext | The prototype reactor became critical on 11 November 2003 and was declared operational on 22⟦ September⟧ 2006 . |
| p66.2 (+0.062) | wikitext | In addition to this de facto loss of⟦ facilities⟧ , the number of aerodromes in the UK has been in decline over the last 50 years , as a result of increasing urbanisation and the closure of airfields built during WWII . |
| p17.9 (-0.356) | HumanEval/66 | """Task ⏎     Write a function that takes a string as input and returns the sum of⟦ the⟧ upper characters only' |
| p36.8 (-0.129) | wikitext | Wilkinson , however , argues that some texts from the late New Kingdom suggest that , as beliefs about the god Amun evolved , he was thought to⟦ approach⟧ omniscience and omnipresence and to transcend the limits of the world in a way that other deities did not . |
| p4.2 (-0.830) | wikitext | as an anxious overthinker using her ca⟦ust⟧ic sarcasm as a weapon against both her own insecurities and the flakes and train wrecks who surround her . |
| p28.9 (-0.203) | HumanEval/74 | ''' ⏎     lst1 = sorted⟦(lst⟧1) |
| p75.7 (+0.147) | wikitext | The long reaction times required for these reactions prevent them from occurring as significant side reactions when synthesizing epox⟦ides⟧ and aziridines . |

## Above p98.2 (kept, high tail)

### highest values (12)

| value | source | context |
| ---: | --- | --- |
| p100.0 (+39.375) | wikitext | In the empire 's complex mix of religious traditions ,⟦ Th⟧oth was transmuted into the legendary esoteric teacher Hermes Trismegistus , and Isis , who was venerated from Britain to Mesopotamia , became the focus of a Greek @-@ style mystery cult . |
| p100.0 (+35.406) | wikitext | Starting on the night of 29 October , sailors on⟦ Th⟧üringen and then on several other battleships , including Markgraf , mutinied . |
| p100.0 (+34.656) | wikitext | Ships from other navies included in the demonstration were the British pre @-@ dreadnought HMS King Edward VII , the Italian pre @-@ dreadnought⟦ Am⟧miraglio di Saint Bon , the French armored cruiser Edgar Quinet , and the German light cruiser SMS Breslau . |
| p100.0 (+33.688) | wikitext | However , the Trail Blazers general manager Stu Inman⟦ cont⟧ended that it was not a matter of drafting a center , but more a matter of taking Sam Bowie over Jordan , in part because Portland already had a guard with similar skills to Jordan , Clyde Drexler . |
| p99.9 (+31.766) | wikitext | In December 2011 all four Devin Townsend Project albums with additional material were released as the⟦ Cont⟧ain Us box set . |
| p99.9 (+27.484) | wikitext | He was a key leader of the September 2006 coup that over⟦th⟧rew the government of Prime Minister Thaksin Shinawatra . |
| p99.9 (+27.188) | wikitext | On October 27 , 2012 , Devin Townsend performed a one @-@ off show covering his musical career called The⟦ Ret⟧inal Circus at Roundhouse in London . |
| p99.9 (+26.500) | wikitext | The more public parts of temples often incorporated small places for prayer , from doorways to⟦ fre⟧estanding chapels near the back of the temple building . |
| p99.9 (+25.953) | wikitext | Another project Townsend has mentioned several times between 2009 and 2012 is Obviouser , an album featuring " creepy , bass driven apocalyptic music " created with an "⟦ Am⟧peg rig " and an " Icelandic choir " . |
| p99.8 (+24.766) | wikitext | However , other details are invented by Vargas Llosa , such as⟦ Am⟧adito 's murder of the brother of the woman he loved . |
| p99.8 (+24.250) | wikitext | National Hurricane Center forecaster Jack⟦ Be⟧ven noted that " as it moved out into the Bahamas , it appeared to take on the characteristics of a tropical storm . |
| p99.8 (+24.031) | wikitext | Under the terms of the treaties of⟦ Vers⟧ailles and St. |

### random tokens in this range (12)

| value | source | context |
| ---: | --- | --- |
| p98.7 (+1.052) | wikitext | In addition , two tracks were also included in the deluxe edition⟦ of⟧ the album : the first , Clarkson 's cover of " I 'll Be Home for Christmas " from iTunes Session ; and the second , her rendition of the first stanza of the ecclesiastical hymn " Oh Come , Oh Come Emmanuel " . |
| p99.0 (+1.328) | HumanEval/56 | def correct_bracketing(brackets: str): ⏎     """ brackets is a string of "<"⟦ and⟧ ">". |
| p99.5 (+3.512) | HumanEval/66 | """Task ⏎     Write a function that takes a string as input and⟦ returns⟧ the sum of the upper characters only' |
| p99.5 (+2.236) | wikitext | But others have argued that the most important pred⟦yn⟧astic gods were , like other elements of Egyptian culture , present all across the country despite the political divisions within it . |
| p99.7 (+13.047) | wikitext | In 2010 , Fey was awarded the Mark⟦ Tw⟧ain Prize for American Humor , becoming the youngest @-@ ever recipient of the award . |
| p99.3 (+1.809) | HumanEval/89 | """Create a function encrypt that takes a string as an argument and ⏎     returns a string encrypted with the alphabet⟦ being⟧ rotated. |
| p99.0 (+1.280) | wikitext | ⟦ V⟧argas Llosa also built an image of the regime with the troubled historical events . |
| p98.3 (+0.866) | wikitext | Although representing part of an architectural tradition of long barrow building that was widespread across Neolithic Europe , the Coldrum Stones belong to a localised regional variant of barrows produced in the vicinity of the River Medway , now known as the Med⟦way⟧ Megaliths . |
| p98.8 (+1.151) | wikitext | The planning process has become a mechanism for addressing local aerodrome @-@ related environmental issues which , particularly regarding noise , are the⟦ main⟧ subjects of public criticism levelled at GA . |
| p100.0 (+35.406) | wikitext | Starting on the night of 29 October , sailors on⟦ Th⟧üringen and then on several other battleships , including Markgraf , mutinied . |
| p99.0 (+1.289) | wikitext | ⟦ In⟧ the small village of Ramgarh , the retired policeman Thakur Baldev Singh ( Sanjeev Kumar ) summons a pair of small @-@ time thieves that he had once arrested . |
| p99.5 (+3.244) | HumanEval/43 | pairs_sum_to_zero takes a list of integers as an input. ⏎     it returns True if there are two distinct⟦ elements⟧ in the list that |
